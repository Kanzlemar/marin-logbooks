# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from iris.client.client import iris_ctx
from openai import APIError, OpenAI
from p0_compare_judges import hosted_judge
from p0_judge_preflight import main as check_judge
from rigging.secrets import get_secret

ROUTES = {
    "/serve/teacher-deepseek-west-188": "teacher-deepseek-v4.1-flash-1214",
    "/serve/teacher-mistral-west-188": "teacher-mistral-5-flash-preview",
}
HOSTED = {"mistralai/mistral-5-flash", "deepseek/deepseek-v4.1-flash-1214"}


def list_models(endpoint, key):
    with OpenAI(base_url=endpoint, api_key=key, max_retries=1) as client:
        return {item.id for item in client.models.list().data}


def main():
    routes = {}
    for route, expected in ROUTES.items():
        endpoint = iris_ctx().client.resolve_endpoint(route).rstrip("/").removesuffix("/v1")
        try:
            routes[route] = expected in list_models(endpoint + "/v1", get_secret("GLM_API_KEY") or "unused")
        except APIError:
            routes[route] = False
    connection = hosted_judge()
    try:
        hosted = list_models(connection.base_url, connection.api_key)
    except APIError:
        hosted = set()
    print(
        "P1_ROUTE_PREFLIGHT",
        json.dumps({"teacher": routes, "hosted": {item: item in hosted for item in HOSTED}}),
        flush=True,
    )
    if not all(routes.values()):
        raise RuntimeError("An assigned teacher is unavailable")
    check_judge()


if __name__ == "__main__":
    main()
