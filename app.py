"""HTTP interface for refund prediction, ticket triage and support conversations."""
from dataclasses import dataclass, field
from datetime import date
from threading import Lock
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_VERSION, RISK_THRESHOLD, UnknownCustomerError, predict_one
from src.text import classify_ticket

app = FastAPI(title="Customer Care API")

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1)]
# Keep values representable in the pandas integer and XGBoost float inputs.
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
Measurement = Annotated[float, Field(ge=0, le=3.4e38)]


class CleanedOrder(BaseModel):
    # A whole cleaned CSV row is also valid. Drop unused fields such as the target.
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="ignore")

    customer_id: NonBlank
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai",
                  "Jaipur", "Lucknow", "Indore", "Coimbatore"]
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food",
                              "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: Count = Field(gt=0)
    order_value_inr: Measurement = Field(gt=0)
    delivery_distance_km: Measurement = Field(gt=0)
    promised_eta_min: Count = Field(gt=0)
    actual_delivery_min: Count
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: Measurement = Field(gt=0)
    customer_tenure_days: Count
    orders_last_90d: Count
    avg_order_value_inr: Measurement
    is_high_value_order: bool

    @field_validator("order_date", mode="before")
    @classmethod
    def parse_order_date(cls, value):
        if not isinstance(value, str) or len(value) != 10:
            raise ValueError("Expected YYYY-MM-DD")
        return date.fromisoformat(value)


class RiskResult(BaseModel):
    risk_probability: Probability
    threshold: Probability
    flag: bool


class Ticket(BaseModel):
    text: NonBlank = Field(validation_alias=AliasChoices("text", "ticket_text"))


class TriageResult(BaseModel):
    category: str
    confidence: Probability


class Question(BaseModel):
    message: NonBlank
    session_id: NonBlank


class AgentResult(BaseModel):
    answer: str
    trace: list[dict[str, Any]]


@dataclass
class Session:
    memory: Memory = field(default_factory=Memory)
    lock: Lock = field(default_factory=Lock)


sessions: dict[str, Session] = {}
sessions_lock = Lock()


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # Avoid echoing ticket text or non-JSON numbers such as infinity.
    errors = [
        {key: error[key] for key in ("loc", "msg", "type")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: CleanedOrder) -> RiskResult:
    try:
        probability = predict_one(order.model_dump(mode="json"))
    except UnknownCustomerError as exc:
        raise HTTPException(status_code=422, detail="Unknown customer_id") from exc
    return RiskResult(risk_probability=probability, threshold=RISK_THRESHOLD,
                      flag=probability >= RISK_THRESHOLD)


@app.post("/triage")
def triage(ticket: Ticket) -> TriageResult:
    category, confidence = classify_ticket(ticket.text)
    return TriageResult(category=category, confidence=confidence)


@app.post("/ask")
def ask(question: Question, response: Response) -> AgentResult:
    with sessions_lock:
        if question.session_id not in sessions:
            sessions[question.session_id] = Session()
        session = sessions[question.session_id]

    # Serialize turns in one conversation while other sessions can run independently.
    with session.lock:
        result = run_agent(question.message, session.memory)
    trace = result["trace"]
    if trace and trace[0]["action"] == "validate":
        response.status_code = 422
    elif trace and trace[0]["action"] == "get_order_details" and "error" in trace[0]["observation"]:
        response.status_code = 404
    return AgentResult(**result)
