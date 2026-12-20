"""Rule-based customer support agent."""
import json
import re

if __package__:
    from .llm import INSUFFICIENT_CONTEXT, MIN_SCORE, build_prompt, mock_llm
    from .memory import Memory
    from .text import classify_ticket
    from .tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy
else:
    from llm import INSUFFICIENT_CONTEXT, MIN_SCORE, build_prompt, mock_llm
    from memory import Memory
    from text import classify_ticket
    from tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy


ORDER_ID = re.compile(r"ORD[0-9]{6}")
# Capture malformed candidates too, without treating the word "order" as an ID.
CANDIDATE = re.compile(r"\bORD(?!er(?:s|ed|ing)?\b)[\w-]*\b", re.I)
DELAY = re.compile(r"\b(late|lateness|later|long wait|delay\w*|compensat\w*|eta|overdue|wallet credit|how much do i get)\b", re.I)
RECALL = re.compile(
    r"\b(remember|recall|remind|(?:previous|first|last) (?:message|question|turn)|"
    r"what (?:did|have) i|what(?: was| is|'s) my (?:name|order (?:id|number)|city|membership level)|"
    r"where am i from|which city|who am i|what city|my name again|"
    r"what do you know about me|which order|(?:mentioned|shared|said|asked) earlier)\b", re.I
)
QUESTION = re.compile(
    r"\?|\b(what|when|why|how|can|could|should|do i|is there|policy|policies|"
    r"rules?|eligible|refunds?|cancel\w*|coupons?|promo|discounts?|fees?|"
    r"gold|escalat\w*|cash on delivery|cod|benefits?)\b", re.I
)
POLICY_TOPICS = {
    "app_or_account": r"app|account|phone|mobile|login",
    "food_quality": r"cold|soggy|spoiled|quality",
    "late_delivery": r"wait|waiting|arrived",
    "payment_failure": r"payment|debited|charged|upi",
    "refund_status": r"money|reimbursement",
    "wrong_or_missing_item": r"wrong|missing|forgot",
}


def _perceive(message, session):
    match = CANDIDATE.search(message)
    order_id = match.group().upper() if match else None
    if not order_id and DELAY.search(message):
        facts = session.key_facts if isinstance(session, Memory) else session.get("key_facts", {})
        order_id = facts.get("order_id", None)
    return {"text": message, "order_id": order_id, "category": None}


def _validate(ticket):
    if not ticket["text"].strip():
        return "Please enter a message so I can help."
    if ticket["order_id"] and not ORDER_ID.fullmatch(ticket["order_id"]):
        return "Please enter ORD followed by six digits, for example ORD001627."


def _session_memory(session):
    """Accept a Memory instance or the original dictionary session."""
    if isinstance(session, Memory):
        return session
    memory = session.get("memory", None)
    if memory is None:
        memory = Memory()
        for turn in session.get("history", []):
            role = "user" if turn["role"] == "user" else "AI"
            memory.add_turn(role, turn.get("text", turn.get("content", "")))
        memory.key_facts.update(session.get("key_facts", {}))
        session.update(memory=memory, history=memory.buffer, key_facts=memory.key_facts)
    return memory


def _recall(message, memory, matches):
    facts = memory.key_facts
    if re.search(r"\bwhich order\b", message, re.I) and re.search(r"\bmy name\b", message, re.I):
        order = facts.get("order_id", "unknown")
        name = facts.get("name", "unknown")
        return f"Your order was {order} and your name is {name}."
    if re.search(r"\b(about|regarding|related to)\b", message, re.I) and matches and not re.search(
        r"\babout me\b", message, re.I
    ):
        match = matches[0]
        return f"On turn {match['turn']} you wrote, \"{match['text']}\""
    if re.search(r"\b(say|said|ask|asked|message|question|turn|told|tell you)\b", message, re.I):
        turns = memory.buffer if re.search(r"\bfirst\b", message, re.I) else reversed(memory.buffer)
        for turn in turns:
            if turn["role"] == "user":
                return turn["text"]
        return "No earlier message in this session."
    for key, pattern in (("name", r"\bname\b"), ("city", r"\bcity\b|where am i from"),
                         ("order_id", r"\border\b"), ("membership_level", r"\bmembership\b")):
        if re.search(pattern, message, re.I):
            return str(facts.get(key, f"I don't have your {key.replace('_', ' ')} yet."))
    return ", ".join(f"{key}: {value}" for key, value in facts.items()) or "No facts remembered yet."


def _plan(ticket):
    text = ticket["text"]
    recall = bool(RECALL.search(text))
    delay = bool(DELAY.search(text))
    order_id = ticket["order_id"]
    steps = []
    if order_id:
        args = {"order_id": order_id}
        steps.extend([
            ("Apply P01 to the delivery delay.", "check_delay_compensation", args),
            ("Estimate refund risk for this order.", "predict_refund_risk", args),
        ])
    topic = POLICY_TOPICS.get(ticket["category"])
    complaint = topic and re.search(rf"\b(?:{topic})\b", text, re.I)
    policy_request = re.search(r"\b(polic(?:y|ies)|rules?|eligible|refunds?|compensation)\b", text, re.I)
    if policy_request or (not recall and (QUESTION.search(text) or complaint or (delay and not order_id))):
        steps.append(("Find relevant handbook sections.", "search_policy", {"query": text}))
    if recall:
        steps.insert(0, ("Recall session information.", "recall", {"message": text}))
    return steps


def _context(ticket, results):
    chunks = []
    if "recall" in results:
        chunks.append({"source": "MEMORY", "text": " ".join(results["recall"].split())})
    policies = results.get("search_policy", [])
    if policies and policies[0]["score"] < MIN_SCORE:
        policies = []
    compensation = results.get("check_delay_compensation")
    if compensation and "error" not in compensation:
        order_id = results["get_order_details"]["order id"]
        summary = {
            "policy_id": "P01",
            "text": (f"Order {order_id} had a delay of {compensation['delay min']} minutes. "
                     f"The wallet credit is INR {compensation['compensation inr']}."),
        }
        if DELAY.search(ticket["text"]) or not policies:
            chunks.append(summary)
        else:
            policies = [*policies, summary]
    chunks.extend(policies)
    for name, result in results.items():
        if name not in {"recall", "search_policy"}:
            chunks.append({"source": "[TOOLS]", "text": f"{name} {json.dumps(result, default=str)}"})
    return chunks


def run_agent(message, session):
    """Run one support turn with a Memory instance or session dictionary."""
    ticket = _perceive(message, session)
    error = _validate(ticket)
    if error:
        return {"answer": error, "trace": [
            {"thought": "Validate the request.", "action": "validate",
             "action_input": ticket, "observation": error}
        ]}

    results, trace = {}, []
    order_id = ticket["order_id"]
    if order_id:
        details = get_order_details(order_id=order_id)
        # Convert pandas scalar values to JSON-compatible Python values.
        details = {key: value.item() if hasattr(value, "item") else value
                   for key, value in details.items()}
        trace.append({"thought": "Verify the order exists.", "action": "get_order_details",
                      "action_input": {"order_id": order_id}, "observation": details})
        if "error" in details:
            return {"answer": f"Sorry, I couldn't find order {order_id}. Please check the ID and try again.",
                    "trace": trace}
        results["get_order_details"] = details

    ticket["category"], _ = classify_ticket(message)
    memory = _session_memory(session)
    matches = memory.recall(message)
    history = memory.history_for_prompt()
    tools = {
        "check_delay_compensation": check_delay_compensation,
        "predict_refund_risk": predict_refund_risk,
        "search_policy": search_policy,
        "recall": lambda message: _recall(message, memory, matches),
    }
    for thought, name, args in _plan(ticket):
        result = tools[name](**args)
        results[name] = result
        trace.append({"thought": thought, "action": name, "action_input": args,
                      "observation": result})

    memory.add_turn("user", message)
    details = results.get("get_order_details", {})
    if "order id" in details:
        memory.key_facts["membership_level"] = details["membership level"]

    chunks = _context(ticket, results)
    if not chunks and re.match(r"^\s*(hi|hello|hey)\b", message, re.I):
        name = memory.key_facts.get("name", "there")
        chunks.append({"source": "MEMORY", "text": f"Hi {name}! How can I help?"})
    if not chunks:
        # Keep the mock's fallback when background memory is the only context.
        chunks.append({"source": INSUFFICIENT_CONTEXT, "text": ""})
    chunks.append({"source": "MEMORY", "text": f"Key facts: {json.dumps(memory.key_facts)}"})
    for match in matches:
        text = " ".join(match["text"].split())
        chunks.append({"source": "MEMORY", "text": f"Recalled turn {match['turn']}: {text}"})
    prompt = build_prompt(message, chunks, history=history)
    answer = mock_llm(prompt)
    memory.add_turn("AI", answer)
    return {"answer": answer, "trace": trace}
