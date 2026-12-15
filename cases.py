from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import csv,hashlib,numpy as np
im=Image.new('RGB',(1550,1000),'white');d=ImageDraw.Draw(im)
def label(x,y,t,s=24,c='#24333b'):
    d.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',s),fill=c,anchor='lm')
label(42,46,'动作候选分散度的四个极端样本',36)
label(42,102,'按成败分别取整条轨迹分箱边际熵的最大与最小值。展示主相机决策帧，末列不是终局帧。',23)
with open('train_episodes.csv') as f:rows=list(csv.DictReader(f))
for i,(ok,high) in enumerate([(1,1),(1,0),(0,1),(0,0)]):
    row=(max if high else min)([r for r in rows if int(r['ok'])==ok],key=lambda x:float(x['raw_h']))
    path=Path('raw')/(row['name']+'.npz');assert hashlib.sha256(path.read_bytes()).hexdigest()==row['raw_sha']
    y=155+208*i
    label(40,y+30,('高分散' if high else '低分散')+' · '+('成功' if ok else '失败'),26,'#007867' if ok else '#bd4123')
    label(40,y+80,row['name'],20);label(40,y+117,f"{float(row['raw_h']):.4f} nat",21);label(40,y+154,row['steps']+' 步结束',21)
    with np.load(path) as z:
        for j in range(int(row['chunks'])):
            x=250+j*160;arr=z[f'{j}_observation.images.image'][0].transpose(1,2,0)
            im.paste(Image.fromarray(arr).resize((153,153)),(x,y));label(x+47,y+176,f't={50*j}',18)
im.save('cases.png');im.resize((930,600)).save('../work/cases_preview.png')
