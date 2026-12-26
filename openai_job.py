"""Optional paid Responses API tool call. Only the description goes to OpenAI."""
import json
import os
import sys
from urllib.request import Request, urlopen
from studio import BASE_URL, Job


def post(url, key, body):
    req = Request(url, data=json.dumps(body).encode(),
                  headers={'Authorization': 'Bearer '+key, 'Content-Type':'application/json'})
    with urlopen(req, timeout=120) as result:
        return json.load(result)


if __name__ == '__main__':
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
    call, = [item for item in response['output'] if item['type']=='function_call' and item['name']=='createJob']
    spec = Job.model_validate_json(call['arguments'])
    print(post(BASE_URL + '/jobs', os.environ['U1_TOKEN'], spec.model_dump()))
