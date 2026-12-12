from studio_adapters.registry import get_adapter
from studio_api.models import Run
from studio_api.services.runs import resume_parameters, resume_route


def test_resume_preserves_field_goal_and_output():
    run = Run(id="resume-goal", operation_id="wf.run", frozen_request={"until": "field"})
    parameters = resume_parameters(run)
    route = resume_route(run)
    assert route["operation_id"] == "wf.field"
    compiled = get_adapter(route["operation_id"]).compile(parameters, "resume-goal").to_dict()
    argv = compiled["argv"]
    assert argv[1] == "field"
    assert parameters["run"].endswith("/resume-goal/cli-output")
