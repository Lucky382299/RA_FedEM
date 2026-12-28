import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'mathtext.fontset':'dejavusans','pdf.fonttype':42})
# draw.io default palette
BL=('#dae8fc','#6c8ebf'); GR=('#d5e8d4','#82b366'); YE=('#fff2cc','#d6b656'); RE=('#f8cecc','#b85450'); PU=('#e1d5e7','#9673a6'); GY=('#f5f5f5','#666666'); OR=('#ffe6cc','#d79b00')
fig=plt.figure(figsize=(7.16,3.9)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,54.5); ax.axis('off')
def box(x,y,w,h,title,body,c,fs=7.0,bo=5.0,bfs=6.3):
    ax.add_patch(Rectangle((x,y),w,h,fc=c[0],ec=c[1],lw=1.0,zorder=2))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=fs,weight='bold',color='#1a1a1a',zorder=3)
    ax.text(x+w/2,y+h-bo,body,ha='center',va='top',fontsize=bfs,color='#333333',zorder=3,linespacing=1.3)
def cont(x,y,w,h,label):
    ax.add_patch(Rectangle((x,y),w,h,fc='none',ec='#4d4d4d',lw=0.9,ls=(0,(4,2)),zorder=1))
    ax.add_patch(Rectangle((x,y+h-3.4),24,3.4,fc='#4d4d4d',ec='#4d4d4d',lw=0.9,zorder=1))
    ax.text(x+1.2,y+h-1.7,label,ha='left',va='center',fontsize=7.2,color='white',weight='bold',zorder=2)
def arr(pts,label=None,lpos=None,col='#333333',ls='-',both=False,ha='left'):
    xs,ys=zip(*pts); ax.plot(xs,ys,color=col,lw=0.9,ls=ls,zorder=1.5,solid_joinstyle='miter')
    ax.annotate('',xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle='-|>',color=col,lw=0.9,mutation_scale=8,shrinkA=0,shrinkB=0),zorder=4)
    if both: ax.annotate('',xy=pts[0],xytext=pts[1],arrowprops=dict(arrowstyle='-|>',color=col,lw=0.9,mutation_scale=8,shrinkA=0,shrinkB=0),zorder=4)
    if label: ax.text(*lpos,label,fontsize=6.1,color=col,ha=ha,va='center',zorder=5,bbox=dict(fc='white',ec='none',pad=0.4))
# containers
def cont2(x,y,w,h,label,hw):
    ax.add_patch(Rectangle((x,y),w,h,fc='none',ec='#4d4d4d',lw=0.9,ls=(0,(4,2)),zorder=1))
    ax.add_patch(Rectangle((x,y+h-3.4),hw,3.4,fc='#4d4d4d',ec='#4d4d4d',lw=0.9,zorder=1))
    ax.text(x+1.2,y+h-1.7,label,ha='left',va='center',fontsize=7.2,color='white',weight='bold',zorder=2)
cont2(1,22.5,98,31.5,'Site $k$ (edge device)',21)
cont2(1,1,98,15.8,'Federated server',17)
Y=33.5; H=13.5
box(3,Y,12.5,H,'Sensors','readings $\\mathbf{x}_t$\nspikes, stuck,\ndrift',GY)
box(19,Y,16,H,'1  Spike layer','causal median of\nlast 3 readings\nthreshold $\\tau_j$',RE)
box(39,Y,19,H,'2  Drift layer','gain/offset Kalman\nstate $\\boldsymbol{\\theta}_t=(a_t,b_t)$\nupdated at references',BL)
box(62,Y,16.5,H,'3  Error band','adaptive drift rate $\\kappa_t$\nconformal level $\\alpha_t$\n$\\hat y_t \\pm h_t$',PU)
box(82.5,Y,14.5,H,'4  Task model','predictor or\nclassifier with\nforgetting',GR)
for x0,x1 in ((15.5,19),(35,39),(58,62),(78.5,82.5)): arr([(x0,Y+H/2),(x1,Y+H/2)])
box(46.5,23.4,10.5,8.5,'Reference','$r_t$: analyser,\nspot check, label',YE,fs=6.6,bo=4.0,bfs=5.9)
box(62,23.4,16.5,8.5,'Scheduler','triggered, probe or\nself-configuring',OR,fs=6.6,bo=4.0,bfs=5.9)
arr([(51.75,31.9),(51.75,Y)])
arr([(70.25,Y),(70.25,31.9)])
arr([(62,26.0),(57,26.0)])
ax.text(59.5,27.3,'request',fontsize=5.4,ha='center',color='#333333')
SY=3; SH=10
box(12,SY,22,SH,'Threshold consensus','median of site\nproposals $\\tau_j^{(k)}$',RE,fs=6.6)
box(37,SY,22,SH,'Federated drift prior','secure sum of $\\ell_k(\\phi)$\n$\\hat\\phi$ = argmax of $\\Sigma_k\\,\\ell_k(\\phi)$',BL,fs=6.6)
box(68,SY,26,SH,'Model aggregation','FedAvg of task-model\nweights',GR,fs=6.6)
for xs,top,lab_up,lab_dn in ((27,Y,'$\\tau_j$','proposals'),(44,Y,'$\\hat\\phi$','masked $\\ell_k(\\phi)$'),(89.75,Y,'weights','updates')):
    arr([(xs-1.4,SY+SH),(xs-1.4,top)],col='#1f4e79')
    arr([(xs+1.4,top),(xs+1.4,SY+SH)],col='#7f7f7f',ls=(0,(3,1.5)))
    ax.text(xs-2.4,19.4,lab_up,fontsize=6.1,color='#1f4e79',ha='right',va='center',bbox=dict(fc='white',ec='none',pad=0.3))
    ax.text(xs+2.4,19.4,lab_dn,fontsize=6.1,color='#555555',ha='left',va='center',bbox=dict(fc='white',ec='none',pad=0.3))
ax.plot([3,8],[0.0,0.0],alpha=0)
fig.savefig('Fig1.pdf'); fig.savefig('/tmp/rfig1.png',dpi=220)
