"""Optional paid Responses API tool call. Only the description goes to OpenAI."""
# ---------------------------------------------------------------------------
# Role
# ---------------------------------------------------------------------------
# Standalone CLI that asks an OpenAI Responses model to fill one createJob
# tool call, validates the arguments with studio.Job, then POSTs that job
# to the local studio. Image bytes never leave the machine; only the text
# prompt is sent to OpenAI. README documents this as the only paid path.
#
# How it connects
# ---------------
# Importing studio starts no server, but it does read U1_PORT, build
# BASE_URL, and generate a process-local TOKEN that this script does not
# use. The local POST uses U1_TOKEN from the environment, which must match
# the token printed by the already-running studio. Job.model_json_schema()
# is the same schema studio serves at /openapi.json.
# ---------------------------------------------------------------------------
import json
import os
import sys
from urllib.request import Request, urlopen
from studio import BASE_URL, Job


def post(url, key, body):
    """POST JSON and decode the JSON response.

    Inputs: url (str); key (bearer token); body (JSON-serializable dict).
    Outputs: parsed JSON object.
    Side effects: one HTTP request with a 120 second timeout. Raises on
    HTTP or JSON errors; callers do not catch them.
    """
    req = Request(url, data=json.dumps(body).encode(),
                  headers={'Authorization': 'Bearer '+key, 'Content-Type':'application/json'})
    with urlopen(req, timeout=120) as result:
        return json.load(result)


if __name__ == '__main__':
    # OpenAI strict tool schemas require every property and forbid defaults.
    schema = Job.model_json_schema()
    schema['required'] = list(schema['properties'])
    for prop in schema['properties'].values():
        prop.pop('default', None)
    response = post('https://api.openai.com/v1/responses', os.environ['OPENAI_API_KEY'], {
        'model':os.environ['OPENAI_MODEL'], 'input':' '.join(sys.argv[1:]),
        'instructions':('Call createJob once. Text generates STL, reference PNG only, image uses '
                         'an existing filename in inputs/. Use empty strings for unused fields. '
                         'Defaults are 100 mm, resolution 256 and display load.'),
        'parallel_tool_calls':False, 'tool_choice':'required', 'store':False,
        'tools':[dict(type='function',name='createJob',strict=True,parameters=schema)]})
    # Exactly one createJob call is expected; unpacking fails otherwise.
    call, = [item for item in response['output'] if item['type']=='function_call' and item['name']=='createJob']
    spec = Job.model_validate_json(call['arguments'])
    print(post(BASE_URL + '/jobs', os.environ['U1_TOKEN'], spec.model_dump()))
