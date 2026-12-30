"""Synthetic campus material classification. A staff member verifies local policy."""
from sklearn.feature_extraction.text import TfidfVectorizer
import csv
labels=['paper','metal','glass']
texts=['paper cardboard newspaper magazine notebook box','metal aluminium steel tin can foil','glass bottle jar container']
vec=TfidfVectorizer().fit(texts)
matrix=vec.transform(texts)
def route(text,t):
    scores=(matrix@vec.transform([text]).T).toarray().ravel()
    if set(text.lower().split()) & {'dirty','broken','coated','battery'} or (scores>0).sum()!=1 or max(scores)<t:
        return 'review'
    return labels[scores.argmax()]
cases={'paper':['paper box','newspaper','notebook','carton'],
       'metal':['steel can','aluminium foil','tin','soda can'],
       'glass':['glass jar','bottle','glass container','window pane'],
       'review':['dirty paper','paper and glass','battery','coated cardboard','broken glass','plastic bottle']}
with open('decisions.csv','w') as f:
    w=csv.writer(f);w.writerow(['threshold','query','expected','decision'])
    for t in [.35,.45,.55]:
        rows=[(t,q,k,route(q,t)) for k,qs in cases.items() for q in qs]
        w.writerows(rows)
        print(t,'correct, suggested, wrong suggestions',sum(k==v for _,_,k,v in rows),
              sum(v!='review' for *_,v in rows),sum(v!='review' and k!=v for _,_,k,v in rows))
        assert route('glass and paper',t)==route('',t)=='review'
