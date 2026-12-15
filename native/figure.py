import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).parent
rows=list(csv.DictReader((root/'base_episodes.csv').open()))
metrics={r['key']:r for r in csv.DictReader((root/'base_summary.csv').open())}
im=Image.new('RGB',(1600,1000),'#ffffff');d=ImageDraw.Draw(im)
ink='#162b42';sub='#455971';line='#d8e1e9';teal='#007c72';rust='#ce491f'
def text(x,y,s,sz=24,c=ink,b=False,anchor='lm'):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',sz)
    d.text((x,y),s,c,font=font,anchor=anchor)
text(70,62,'失败轨迹的熵差异，集中在哪一维？',46,b=True)
text(70,138,'OpenVLA-7B    /    LIBERO-Long 任务 0    /    4 个初始布局 × 8 次随机采样    /    10,735 步',26,sub)
for i,(label,c) in enumerate([('成功  25',teal),('失败  7',rust)]):
    x=1190+180*i;d.ellipse((x,128,x+20,148),fill=c);text(x+32,138,label,24,c,True)
d.line((70,182,1530,182),line,2)
for k,(key,title,limits) in enumerate([('H_early','前 150 步  ·  七维平均条件熵',(.26,.46)),('H_binary150','前 150 步  ·  夹爪开关二元熵',(0,.03)),('H','全程  ·  七维平均条件熵',(.28,.48)),('H_binary','全程  ·  夹爪开关二元熵',(0,.15))]):
    x=70+750*(k%2);y=234+342*(k//2);r=metrics[key];a,b=limits
    text(x,y,title,27,ink,True);text(x+686,y,f"AUC  {float(r['auc']):.3f}",25,sub,True,'rm')
    for j in range(6):
        xx=x+103+110*j;d.line((xx,y+41,xx,y+233),line,2)
        text(xx,y+257,f'{a+(b-a)*j/5:.3f}',20,sub,anchor='mm')
    for j in range(4):
        seed=str(83200+j);yy=y+65+j*47;text(x,yy,seed,21,sub)
        for row in rows:
            if row['seed']!=seed:continue
            xx=x+103+550*(float(row[key])-a)/(b-a);p=yy+(int(row['rep'])-3.5)*4.2
            d.ellipse((xx-8,p-8,xx+8,p+8),fill=teal if row['ok']=='1' else rust,outline='white',width=2)
d.line((70,878,1530,878),line,2)
text(70,917,'每点一条轨迹，横轴单位为 nat。AUC 以高熵预测失败。全程含终局信息，不能解释为早期预测。',24,ink)
text(70,962,'仅 3 个布局同时出现成功和失败，组内差异的双侧符号翻转检验最小 p = 0.25。夹爪指标为探索性分析。',23,sub)
im.save(root/'entropy.png')
