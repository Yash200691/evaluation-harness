from src.agent_eval.models.task import Task
from src.agent_eval.models.tool_call import ToolCallRecord

obj1=Task(
    task_id="task_001",
    description="This is a sample task.",
    constraints={"input_format": "string"},
    expected_outcome={"output_format": "string"},
    max_steps=5
)
obj2=ToolCallRecord(
    tool_name="sample_tool",
    arguments={"arg1": "value1", "arg2": 2},
    result={"message": "completed"},
    status="success",
    sequence_id=0,
)

def test_phase1_models_construct():
    assert obj1.task_id == "task_001"
    assert obj2.tool_name == "sample_tool"
