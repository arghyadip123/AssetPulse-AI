import uvicorn
if __name__ == '__main__':
    print('AssetPulse AI: http://127.0.0.1:8000',flush=True)
    uvicorn.run('app.main:api',host='127.0.0.1',port=8000)
