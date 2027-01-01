import json, os, urllib.request

base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
user = os.environ['TENSOR_AGENT_USER']
pw = os.environ['TENSOR_AGENT_PASS']

req = urllib.request.Request(
    base + '/auth/login',
    data=json.dumps({'username': user, 'password': pw}).encode(),
    headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=30) as r:
    tok = json.load(r).get('access_token', '')
print('TOKEN_LEN', len(tok))

payload = open('/tmp/m37891_report.json', 'rb').read()
req2 = urllib.request.Request(
    base + '/tensor/reports', data=payload,
    headers={'Authorization': 'Bearer ' + tok,
             'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(req2, timeout=60) as r:
        print('STATUS', r.status)
        print(r.read().decode()[:800])
except urllib.error.HTTPError as e:
    print('HTTP_ERROR', e.code)
    print(e.read().decode()[:800])
