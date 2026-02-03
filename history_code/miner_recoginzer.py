import requests

# 上传PDF文件进行解析
with open('test/601728-中国电信-2024-n.pdf', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/file_parse',
        files={'files': f},
        data={
            'backend': 'pipeline',
            'lang': 'ch',
            'formula_enable': True,
            'table_enable': True
        }
    )

result = response.json()
print(result)