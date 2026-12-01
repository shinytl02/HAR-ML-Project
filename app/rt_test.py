import asyncio, json
from playwright.async_api import async_playwright
demo=json.load(open('demo.json'))
async def run(label):
    w=[d for d in demo if d['label']==label]
    acc=sum([d['acc'][:20] for d in w],[]); gyr=sum([d['gyr'][:20] for d in w],[])   # ~8초 연속 20Hz
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':390,'height':900})
        errs=[]; pg.on('pageerror',lambda e: errs.append(str(e)))
        await pg.goto('file://' + __import__('os').path.abspath('app/index.html'))
        await pg.evaluate("""([acc,gyr])=>{ window.isSecureContext; 
          document.getElementById('start').click();
          let i=0; const r2d=180/Math.PI;
          const id=setInterval(()=>{ const k=Math.floor(i/3)%acc.length; i++;
            const a=acc[k], g=gyr[k];
            window.dispatchEvent(new DeviceMotionEvent('devicemotion',{accelerationIncludingGravity:{x:a[0],y:a[1],z:a[2]},
              rotationRate:{alpha:g[2]*r2d,beta:g[0]*r2d,gamma:g[1]*r2d},interval:16.7})); },16.7); }""",[acc,gyr])
        await pg.wait_for_timeout(9000)
        print(f'{label:9s} → 화면: {await pg.inner_text("#label")} ({await pg.inner_text("#conf")}) | rate {await pg.inner_text("#rate")} | errors {errs}')
        if label=='Walking': await pg.screenshot(path='shot_rt.png')
        await b.close()
async def main():
    for l in ['Walking','Jogging','Stairs','Sitting','Standing']: await run(l)
asyncio.run(main())
