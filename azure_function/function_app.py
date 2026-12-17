"""The deadline tool as an Azure Function (HTTP trigger, Python v2 model).

Same code as src/api/deadline_api.py: the handler only parses JSON and calls
calculate_deadlines. No model is involved. Build the folder to deploy with:

  python -m scripts.package_function
"""
import json

import azure.functions as func

from src.api.deadline_api import handle
from src.core.deadline import DeadlineError

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)


def _reply(payload, status=200) -> func.HttpResponse:
    return func.HttpResponse(json.dumps(payload, indent=2), status_code=status,
                             mimetype="application/json")


@app.route(route="deadline", methods=["POST"])
def deadline(req: func.HttpRequest) -> func.HttpResponse:
    if len(req.get_body()) > 10_000:
        return _reply({"error": "Body too large"}, 400)
    try:
        return _reply(handle(req.get_json()))
    except (DeadlineError, ValueError) as error:        # bad JSON is a ValueError too
        return _reply({"error": str(error)}, 400)


@app.route(route="health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    return _reply({"status": "ok"})
