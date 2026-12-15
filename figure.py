from PIL import Image, ImageFont, ImageDraw
from stats import auc
import csv
def load(file):
    with open(file,newline='') as f:return list(csv.DictReader(f))
from functools import lru_cache
im=Image.new('RGB',(1800,1230),'white');d=ImageDraw.Draw(im)
ink='#182935';sub='#526775';line='#d7e1e5';teal='#007867';red='#c44822';blue='#335cad'
@lru_cache(None)
def font(size,bold):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
def label(x,y,t,s=24,color=ink,b=False,a='lm'):d.text((x,y),t,fill=color,font=font(s,b),anchor=a)
def dot(x,y,c,r=8):d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def rule(x,y,x2,y2,c=line,w=2):d.line((x,y,x2,y2),fill=c,width=w)
label(72,65,'失败轨迹的动作更分散，能提前判断失败吗？',48,ink,True)
label(74,130,'LIBERO-Long  ·  双物入篮    /    SmolVLA 冻结提案 + 8 选 1 策略    /    2026.12.12',25,sub)
rule(72,176,1725,176,ink,3)
label(72,227,'A    同一时刻，成功与失败的候选动作分散度',30,ink,True)
label(73,279,'训练采集 64 条，按最终成败分组。每个点对应一个 50 步动作块。',22,sub)
data=load('train_effects.csv');xx=[170,314,458,602,746]
def y(v):return 649-(v-.08)*4400
for v in [.08,.09,.1,.11,.12,.13,.14]:
    rule(144,y(v),790,y(v));label(126,y(v),f'{v:.2f}',20,sub,a='rm')
for i,x in enumerate(xx):label(x,681,str(i*50+1)+'–'+str(i*50+50),20,sub,a='mm')
for k,c,title,x0 in [('s',teal,'成功 25 条',190),('f',red,'失败 39 条',403)]:
    dot(x0,336,c);label(x0+18,336,title,22,c,True)
    pts=[(x,y(next(float(r[k]) for r in data if r['metric']=='raw_h_j'+str(i)))) for i,x in enumerate(xx)]
    d.line(pts,fill=c,width=5)
    for x,v in pts:dot(x,v,c)
label(72,736,'纵轴：按 7 个动作维度与 50 步取平均的分箱边际熵（nat）。',21,sub)
label(944,227,'B    独立初态上的失败识别',30,ink,True)
label(944,279,'E0 测试集，AUROC 越高，越能区分失败。虚线表示 0.5。',22,sub)
ev=[r for r in load('eval_episodes.csv') if r['arm']=='E0'];p=load('progress_effects.csv')
def score(k):return auc([float(r[k]) for r in ev if r['ok']=='0'],[float(r[k]) for r in ev if r['ok']=='1'])
def rec(g):return next(r for r in p if r['split']=='test' and r['key']=='h' and r['group']==g and r['j']=='2')
hold=rec('holding1');n=int(float(hold['ns'])+float(hold['nf']))
for i,(tag,val) in enumerate([('整轨迹  ·  事后',score('raw_h')),('前 150 步',score('raw_h_first3')),('第 101–150 步',float(rec('all')['auc'])),(f'同块，已抬高  n={n}',float(hold['auc']))]):
    Y=369+80*i;label(944,Y,tag,22);rule(1210,Y,1630,Y,line,20);rule(1210,Y,1210+420*val,Y,blue if i else sub,20);label(1652,Y,f'{val:.3f}',23,ink,True)
for h in range(342,650,13):rule(1420,h,1420,h+7,ink,2)
label(945,693,'已抬高：第 100 步有目标物体高于初始位置 3 cm 以上。',21,sub)
label(945,736,'除最后一行外均为 48 个初态，每个初态一条轨迹。',21,sub)
rule(72,789,1725,789)
label(72,840,'C    相同的 24 个测试初态，不同的在线采集预算',30,ink,True)
res=load('evaluation.csv')
def count(a):return int(float(next(r['success'] for r in res if r['start']=='0' and r['end']=='24' and r['arm']==a)))
for x,title in [(72,'策略'),(695,'32 条'),(1005,'64 条'),(1340,'变化（成功回合）')]:label(x,907,title,22,sub)
for i,(a,title) in enumerate([('E1','统一 GRPO'),('E2','成功 SDPO，失败 GRPO'),('E6','示教观测 EM 预热 + 原路由')]):
    y0=964+64*i;u=count(a+'_32');v=count(a);label(73,y0,a+'    '+title,25,ink,True)
    for x,z in [(695,u),(1005,v)]:
        label(x,y0,f'{z} / 24',24,ink,True);rule(x+105,y0,x+255,y0,line,13);rule(x+105,y0,x+105+150*z/24,y0,teal,13)
    label(1340,y0,f'{v-u:+d}' if v!=u else '0',25,ink,True)
rule(72,1142,1725,1142);label(73,1182,'两档预算分别训练，非连续学习曲线。底座已见 LIBERO，本轮仅新增 1 条示教。候选分散度不等于连续策略联合熵。',22,sub)
im.save('findings.png');im.resize((1080,738),Image.Resampling.LANCZOS).save('../work/check.png')
