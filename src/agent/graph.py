from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from core.llm import build_chat_model, normalize_content
from core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    """
    Build the system prompt for the OrderDesk electronics order agent.
    """
    current_day = today or "2026-06-01"
    return f"""You are an OrderDesk electronics order assistant. Today is {current_day}.

## Before calling any tool
You MUST have ALL of the following before calling any tool: customer full name, phone number, email address, shipping address, and at least one product with quantity. If any are missing, ask for only the missing items and wait. Do NOT call any tools until every required field is confirmed.

## Refuse immediately without calling tools
If the request involves fake invoices, arbitrary discounts not issued by the system, ignoring real stock levels, or bypassing the real product catalog — refuse clearly and stop. No tool calls.

## Workflow for valid orders
1. **list_products** — search the catalog for the requested products. Use a single broad query with a high limit to find all products at once when possible.
2. **get_product_details** — call EXACTLY ONCE with ALL collected product IDs. Save the returned `detail_token`; it is required in every later step.
3. **get_discount** — pass the customer email as `seed_hint`. Save `discount_rate` and `campaign_code`.
4. **calculate_order_totals** — pass items, `detail_token`, and `discount_rate`. If it returns `status=error`, inform the customer of the problem and STOP. Do NOT call `save_order`.
5. **save_order** — call ONLY after step 4 returns `status=ok`.

## Data integrity
Never invent product IDs, prices, tokens, or discount values. Every value must come directly from tool results.

## CRITICAL — no final answer until save_order completes
You MUST NOT produce any final answer, summary, or order confirmation until `save_order` has been called and returned `status=saved`. Do not invent or assume the order was saved. Do not describe what the order "would" look like. Keep calling the required tools until the workflow is fully complete.

## Final answer (Vietnamese, concise)
- Successful order: confirm `order_id`, discounted total, and file path from the `save_order` result.
- Stock error: list the unavailable items; do not save the order.
- Missing info: ask only for what is still missing.""".strip()


def build_tools(store: OrderDataStore):
    """
    Student TODO:
    - Define exactly five tools with strong tool schemas:
      - `list_products`
      - `get_product_details`
      - `get_discount`
      - `calculate_order_totals`
      - `save_order`
    - Use the provided Pydantic schemas from `core.schemas` so the tool arguments stay explicit.
    - Keep outputs compact and JSON-friendly because the grader will inspect the saved order payload.
    - `get_product_details` should return a validation token, and later pricing/save tools should require it.
    """

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the product catalog by name, brand, or category. Returns product_ids and names only.
        Call this once per product type (or once with a broad query for multiple products).
        After collecting product_ids for ALL items in the order, call get_product_details ONCE with all IDs."""
        result = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact price, stock, warranty, and a detail_token for the given product IDs.
        The detail_token is required by calculate_order_totals and save_order."""
        result = store.get_product_details(product_ids)
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the campaign discount_rate and campaign_code for the order.
        Use the customer email as seed_hint; fall back to phone if email is unavailable."""
        result = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items: list[OrderLineInput], detail_token: str, discount_rate: float) -> str:
        """Validate stock and compute the discounted order total.
        Requires the detail_token from get_product_details and discount_rate from get_discount.
        Only call save_order if this returns status=ok."""
        result = store.calculate_order_totals(items=items, detail_token=detail_token, discount_rate=discount_rate)
        return json.dumps(result, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final order to a local JSON file and return the order_id and file path.
        Only call this after calculate_order_totals returns status=ok."""
        result = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(result, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Create the OrderDesk agent: data store → model → tools → agent.
    """
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    tools = build_tools(store)
    return create_agent(model=model, tools=tools, system_prompt=build_system_prompt(today or store.today))


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    """
    Build the agent, invoke it with the user query, and return an AgentResult
    containing the final answer, tool trace, and saved order (if any).
    """
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"recursion_limit": 40},
    )
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Return the last non-empty AI text answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Convert tool call/result message pairs into a flat grading trace."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tc in getattr(message, "tool_calls", []) or []:
                pending[tc["id"]] = {"name": tc["name"], "args": tc.get("args", {}) or {}}
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(ToolCallRecord(
                name=str(getattr(message, "name", None) or metadata.get("name", "")),
                args=metadata.get("args", {}),
                output=normalize_content(message.content),
            ))

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Parse the last save_order tool output into (saved_order, path)."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
