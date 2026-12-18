from collections import defaultdict
import numpy as np


def confusion(y_true, y_pred, n_classes):
    mat = np.zeros((n_classes,n_classes),dtype=int)
    for true,pred in zip(y_true,y_pred):
        mat[int(true),int(pred)]+=1
    return mat


def macro_f1(mat):
    vals=[]
    for i in range(len(mat)):
        tp=mat[i,i]
        p=tp/(mat[:,i].sum()+1e-12)
        r=tp/(mat[i,:].sum()+1e-12)
        vals.append(2*p*r/(p+r+1e-12))
    return float(np.mean(vals))


def stats(y_true,y_pred,n_classes):
    mat=confusion(y_true,y_pred,n_classes)
    acc=float(np.mean(np.asarray(y_true)==np.asarray(y_pred))) if len(y_true) else 0
    return {'accuracy':acc,'macro_f1':macro_f1(mat),'confusion':mat}


def video_level(probs, y, meta):
    batches=defaultdict(lambda:{'probs':[],'label':None})
    for p,lab,m in zip(probs,y,meta):
        k=m['video_id']
        batches[k]['probs'].append(p)
        if batches[k]['label'] is not None and batches[k]['label'] != int(lab):
            raise ValueError(f'Inconsistent labels within video {k}')
        batches[k]['label']=int(lab)
    result=[]
    for video in sorted(batches):
        b=batches[video]
        pr=np.mean(b['probs'],axis=0)
        result.append({'video_id':video, 'actual':b['label'],
                       'predicted':int(np.argmax(pr)), 'confidence':float(pr.max()),
                       'windows':len(b['probs'])})
    return result
