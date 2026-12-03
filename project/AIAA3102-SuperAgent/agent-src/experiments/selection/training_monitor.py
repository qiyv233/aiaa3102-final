"""Detect sustained generalization loss in grouped binary classification training."""
from math import ceil
from statistics import mean


def overfit_signal(history):
    """Each checkpoint has matching per-fold train/held losses (evaluation mode)."""
    if len(history)<4:
        return {"state":"warming_up","worsening_folds":0,"fold_count":len(history[-1]["folds"])}
    recent=history[-4:]
    first,last=recent[0],recent[-1]
    count=len(first["folds"])
    if count==0 or any(len(row["folds"])!=count for row in recent):
        raise ValueError("Fold identities must stay fixed within one training phase")
    worsening=0
    for idx in range(count):
        values=[row["folds"][idx] for row in recent]
        train=[v["train"] for v in values];held=[v["held"] for v in values]
        rising=sum(b>a for a,b in zip(held,held[1:]))>=2
        fits_training=(train[0]-train[-1]>=.002 or max(train)<=.02)
        loss_rise=held[-1]-held[0]
        if (rising and fits_training and loss_rise>=max(.01,.015*held[0])
                and loss_rise-(train[-1]-train[0])>=.01):
            worsening+=1
    votes_needed=ceil(.75*count)
    min_gain=ceil(.001*last["rows"])
    improves=any(last[key]-first[key]>=min_gain for key in ("neural","blend"))
    divergent=worsening>=votes_needed
    state="mixed" if divergent and improves else "overfit_warning" if divergent else "normal"
    return dict(state=state,worsening_folds=worsening,fold_count=count,
                mean_held_change=round(mean(b["held"]-a["held"] for a,b in zip(first["folds"],last["folds"])),5),
                useful_accuracy_gain=improves)


def assess(history):
    signal=overfit_signal(history)
    if signal["state"]=="overfit_warning" and len(history)>=5:
        if overfit_signal(history[:-1])["state"]=="overfit_warning":
            signal["state"]="overfit_confirmed"
    return signal
