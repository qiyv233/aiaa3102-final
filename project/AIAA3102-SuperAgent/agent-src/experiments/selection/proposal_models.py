"""Trainable proposal components. The planner supplies typed parameters, never executable code."""
import numpy as np
from scipy.sparse import hstack, csr_matrix
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import vstack
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier
from challengers import TabularNet
from paired_text import style_difference


class ConfiguredTabM(TabularNet):
    def __init__(self, width, dropout):
        self.width, self.dropout = width, dropout

    def net(self):
        from tabm import TabM
        return TabM.make(n_num_features=0, cat_cardinalities=self.sizes, d_out=2,
                         n_blocks=2, d_block=self.width, k=8, dropout=self.dropout)


class ProposalModel:
    def __init__(self, task, config):
        self.task, self.config = task, config

    def text(self, x, fit):
        c = self.config
        a,b = (x.iloc[:,i].fillna("").astype(str).tolist() for i in (0,1))
        if c["view"]=="edit":
            def removed(left,right):
                words=set(right.lower().split())
                return " ".join(w for w in left.split() if w.lower() not in words)
            a,b = ([removed(u,v) for u,v in zip(a,b)], [removed(v,u) for u,v in zip(a,b)])
        elif c["view"]=="edges":
            def edges(v):
                w=v.split()
                return " ".join(w[:4]+w[-4:]) if len(w)>8 else v
            a,b=list(map(edges,a)),list(map(edges,b))
        if fit:
            self.vectors=[]
            for kind in (["word","char"] if c["analyzer"]=="both" else [c["analyzer"]]):
                limits=(1,c["word_max"]) if kind=="word" else (3,c["char_max"])
                vec=TfidfVectorizer(analyzer=kind,ngram_range=limits,min_df=2,
                                    sublinear_tf=True,max_features=45000)
                self.vectors.append(vec.fit(a+b))
        parts=[v.transform(a)-v.transform(b) for v in self.vectors]
        if c["style"]>0:
            raw=style_difference(x)
            if fit:self.scaler=StandardScaler(with_mean=False).fit(raw)
            parts.append(csr_matrix(self.scaler.transform(raw)*c["style"]))
        return hstack(parts,format="csr")

    def table(self,x):
        z=x.fillna("<missing>").astype(str).copy()
        for i,(a,b) in enumerate(self.config["crosses"]):
            z[f"derived_{i}"]=z[a].str.len().astype(str)+":"+z[a]+z[b]
        return z

    def fit(self,x,y):
        c=self.config
        y=np.asarray(y,dtype=int)
        if self.task=="headline":
            z=self.text(x,True)
            if c["family"]=="neighbors":
                self.memory=NearestNeighbors(n_neighbors=c["neighbors"],metric="cosine",algorithm="brute").fit(vstack([z,-z]))
                self.outcomes=np.concatenate([y,1-y])
                return self
            if c["family"]=="kernel":
                self.kernel=Nystroem(gamma=c["gamma"],n_components=96,random_state=113)
                self.kernel.fit(z)
                z=self.kernel.transform(z)-self.kernel.transform(-z)
            if c["family"]=="margin":
                self.model=LinearSVC(C=c["C"],fit_intercept=False,random_state=113,max_iter=3000)
            else:
                self.model=LogisticRegression(C=c["C"],fit_intercept=False,solver="liblinear",random_state=113)
        else:
            z=self.table(x)
            if c["family"]=="tabm":
                self.model=ConfiguredTabM(c["width"],c["dropout"]).fit(z,y)
                return self
            if c["family"]=="hist":
                self.encoder=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=np.nan,
                                            max_categories=220,dtype=np.float64)
                z=self.encoder.fit_transform(z)
                self.model=HistGradientBoostingClassifier(max_iter=c["iterations"],max_leaf_nodes=2**c["depth"],
                       learning_rate=c["lr"],l2_regularization=c["l2"],categorical_features=np.ones(z.shape[1],bool),
                       early_stopping=False,random_state=113)
            elif c["family"]=="boost":
                self.model=CatBoostClassifier(iterations=c["iterations"],depth=c["depth"],learning_rate=c["lr"],
                     l2_leaf_reg=c["l2"],random_seed=113,thread_count=2,verbose=False,allow_writing_files=False,
                     cat_features=list(z))
            else:
                self.encoder=OneHotEncoder(handle_unknown="ignore")
                z=self.encoder.fit_transform(z)
                if c["family"]=="forest":
                    self.model=ExtraTreesClassifier(n_estimators=c["iterations"],min_samples_leaf=c["leaf"],n_jobs=2,random_state=113)
                else:
                    self.model=LogisticRegression(C=c["C"],solver="liblinear",random_state=113)
        self.model.fit(z,y)
        return self

    def prob(self,x):
        if self.task=="headline":
            z=self.text(x,False)
            if self.config["family"]=="neighbors":
                out=[]
                for start in range(0,z.shape[0],96):
                    batch=z[start:start+96]
                    def vote(v):
                        dist,idx=self.memory.kneighbors(v)
                        w=np.maximum(1-dist,.001)**2
                        return (w*self.outcomes[idx]).sum(1)/w.sum(1)
                    out.append((vote(batch)+1-vote(-batch))/2)
                return np.concatenate(out)
            if self.config["family"]=="kernel":
                z=self.kernel.transform(z)-self.kernel.transform(-z)
            if self.config["family"]=="margin":
                return expit(self.model.decision_function(z))
        else:
            z=self.table(x)
            if self.config["family"]=="tabm":
                return self.model.prob(z)
            if self.config["family"] in ("forest","logit","hist"):
                z=self.encoder.transform(z)
        return self.model.predict_proba(z)[:,1]


class ProtectedBlend:
    def __init__(self, baseline, challenger, weight):
        self.baseline,self.challenger,self.weight=baseline,challenger,weight

    def prob(self,x):
        from models import infer
        return (1-self.weight)*infer(self.baseline,x)[:,1]+self.weight*self.challenger.prob(x)
