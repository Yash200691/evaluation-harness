"""Small declarative registry for environment-specific tool semantics."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolArgumentSpec(BaseModel):
    value_type: Literal["string", "integer", "number", "boolean", "object", "array"]
    required: bool = False
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None
    allowed_values: list[Any] | None = None


class ToolSpec(BaseModel):
    name: str
    description: str
    arguments: dict[str, ToolArgumentSpec] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list)
    reference_argument: str | None = None
    emitted_identifier_paths: list[str] = Field(default_factory=list)
    success_result_path: str | None = None
    useful_result_path: str | None = None
    useful_result_kind: Literal["truthy", "nonempty_collection"] = "truthy"
    repeated_use_policy: Literal["penalize_immediate_useful_repeat", "allow"] = "penalize_immediate_useful_repeat"
    changes_state: bool = False
    request_constraint_arguments: list[str] = Field(default_factory=list)


class ToolRegistry(BaseModel):
    tools: list[ToolSpec]

    def __init__(self, **data: Any):
        super().__init__(**data)
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Tool registry names must be unique")

    def get(self, tool_name: str) -> ToolSpec | None:
        return next((tool for tool in self.tools if tool.name == tool_name), None)

    @property
    def names(self) -> set[str]:
        return {tool.name for tool in self.tools}


def result_path_values(value: Any, path: str | None) -> list[Any]:
    """Read dot-separated result paths; `[]` expands a list at that segment."""
    if not path:
        return []
    values = [value]
    for segment in path.split("."):
        expand = segment.endswith("[]")
        key = segment[:-2] if expand else segment
        next_values = []
        for current in values:
            if not isinstance(current, dict) or key not in current:
                continue
            child = current[key]
            if expand:
                if isinstance(child, list):
                    next_values.extend(child)
            else:
                next_values.append(child)
        values = next_values
    return values


def call_result_succeeded(call: Any, spec: ToolSpec | None) -> bool | None:
    if call.status == "failure":
        return False
    if call.status != "success":
        return None
    result = call.result if isinstance(call.result, dict) else {}
    if "error" in result:
        return False
    if spec and spec.success_result_path:
        values = result_path_values(result, spec.success_result_path)
        return values[0] if values and isinstance(values[0], bool) else None
    if result.get("success") is False:
        return False
    return True


SHOPPING_TOOL_REGISTRY = ToolRegistry(tools=[
    ToolSpec(
        name="search_products",
        description="Find catalog items matching optional category, price, and RAM constraints.",
        arguments={
            "category": ToolArgumentSpec(value_type="string", nullable=True),
            "max_price": ToolArgumentSpec(value_type="number", nullable=True, minimum=0.01),
            "min_ram": ToolArgumentSpec(value_type="integer", nullable=True, minimum=1),
        },
        useful_result_path="products",
        useful_result_kind="nonempty_collection",
        emitted_identifier_paths=["products[].product_id"],
        request_constraint_arguments=["category", "max_price", "min_ram"],
    ),
    ToolSpec(
        name="get_product_details",
        description="Retrieve one catalog product by product ID.",
        arguments={"product_id": ToolArgumentSpec(value_type="string", required=True)},
        reference_argument="product_id",
        useful_result_path="product.product_id",
        emitted_identifier_paths=["product.product_id"],
    ),
    ToolSpec(
        name="add_to_cart",
        description="Add a positive quantity of an available product to the cart.",
        arguments={
            "product_id": ToolArgumentSpec(value_type="string", required=True),
            "quantity": ToolArgumentSpec(value_type="integer", required=True, minimum=1),
        },
        reference_argument="product_id",
        success_result_path="success",
        changes_state=True,
        repeated_use_policy="allow",
    ),
    ToolSpec(
        name="checkout",
        description="Complete purchase for a populated cart.",
        dependencies=["add_to_cart"],
        success_result_path="success",
        changes_state=True,
    ),
])
