"""Compact alternatives for when the main search cannot fit its models."""
import numpy as np
from PIL import Image, ImageOps
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from scipy.sparse import vstack

ALTERNATIVE={"table":"record_linear","categorical":"record_linear","text":"hashed_text",
             "pair":"hashed_difference","image":"pixel_neighbors"}


def rows(frame):
    return frame.fillna("").to_dict("records")


def texts(frame):
    return frame.fillna("").astype(str).agg(" ".join,axis=1).tolist()


def pixels(frame):
    result=[]
    for item in frame.iloc[:,0]:
        if hasattr(item,"seek"):
            item.seek(0)
        with Image.open(item) as image:
            result.append(np.asarray(ImageOps.fit(image.convert("L"),(16,16)),dtype=np.float32).ravel()/255)
    return np.stack(result)


def hashes():
    return HashingVectorizer(analyzer="char",ngram_range=(2,4),n_features=2**15)


class PairDifference:
    def fit(self,x,y):
        self.classes_=np.unique(y)
        self.encoder=hashes()
        z=self.encoder.transform(x.iloc[:,0].fillna(""))-self.encoder.transform(x.iloc[:,1].fillna(""))
        flipped=np.where(y==self.classes_[0],self.classes_[1],self.classes_[0])
        self.model=LogisticRegression(fit_intercept=False,max_iter=500).fit(vstack([z,-z]),np.r_[y,flipped])
        return self

    def predict_proba(self,x):
        return self.model.predict_proba(self.encoder.transform(x.iloc[:,0].fillna(""))-
                                        self.encoder.transform(x.iloc[:,1].fillna("")))


def build_alternative(kind, fit_rows):
    if kind=="pair":
        return PairDifference()
    if kind=="image":
        return make_pipeline(FunctionTransformer(pixels),KNeighborsClassifier(n_neighbors=min(fit_rows,5),weights="distance"))
    classifier=LogisticRegression(max_iter=500)
    if kind=="text":
        return make_pipeline(FunctionTransformer(texts),hashes(),classifier)
    return make_pipeline(FunctionTransformer(rows),DictVectorizer(),StandardScaler(with_mean=False),classifier)
