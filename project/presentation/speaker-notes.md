# Presentation notes

## 1. A general classification agent

Two headlines describe the same story. Which one earned more clicks? A driver receives a coupon. Will they accept it? We gave both problems to one agent. I’ll show you what it trained, how it chose between models, and how those choices held up on released validation data.



Sources

Package folder: AIAA3102-SuperAgent
README.md
results/public-scorecard.json

## 2. The two course tasks

For headlines, the unit is a pair, so a useful feature describes how one headline differs from the other. For coupons, the unit is a survey response. The same offer can be attractive on one trip and inconvenient on another. That difference matters when the agent chooses what to train.



Sources

Package folder: AIAA3102-SuperAgent
logs/headline/task.json
logs/coupon/task.json

## 3. How the agent trains and selects a model

The agent reads the task description and training schema. Related records stay together when we split the data. Candidate models face the same four folds, so we can count exactly which predictions changed. We then ask whether the gain survives on training rows held aside for confirmation. DeepSeek also directs a separate search, and every proposal has to earn its place on measured performance.



Sources

Run folder: 运行记录/20261203-185802-750756
headline/primary/protocol.json
coupon/primary/protocol.json
headline/planner-status.json
coupon/planner-status.json

## 4. What Qwen added to headline prediction

Two headlines can share most of their words yet make different promises to the reader. We kept the word and style model and added two representations from Qwen. The click labels taught the classifier how much those differences mattered. The combined model improved all four folds. On the separate confirmation set it corrected 292 baseline errors and introduced 171, leaving 121 more pairs correct.



Sources

Run folder: 运行记录/20261203-185802-750756
headline/primary/challenger.json
headline/primary/confirmation.npz

## 5. Coupon prediction with an ensemble

The coupon model starts from how similar survey profiles respond. We gave that predictor half the vote and shared the rest among logistic regression, boosting and a factor model. It gained 43 correct responses over four folds. On confirmation, it fixed 64 errors and lost 49 previous successes. That smaller but positive margin explains why the agent kept the ensemble.



Sources

Run folder: 运行记录/20261203-185802-750756
coupon/primary/challenger.json
coupon/primary/confirmation.npz

## 6. Results on released course validation

Here are the figures to remember. The headline model answered 714 pairs correctly, 70 more than the lexical reference on the same 940 pairs. That is a gain of 7.45 percentage points. The coupon model answered 1,558 correctly and reproduced the frozen reference predictions. These are released validation results. The designated tests stayed sealed for this run.



Sources

Package folder: AIAA3102-SuperAgent
results/public-scorecard.json
evidence/confidence.json

## 7. Which decisions were harder?

Accuracy averages over quite different errors. The headline model recognized the two winning positions at similar rates. On coupons the gap was wider. It recovered about 84 percent of accepts but only 67 percent of refusals. If we wanted to reduce unwanted offers, those 285 false accepts are the first decisions we would investigate.



Sources

Package folder: AIAA3102-SuperAgent
evidence/confidence.json

## 8. Four checks on unfamiliar tasks

We also checked whether the same entry point could train on other inputs. Wine and spoken-intent text use macro F1, so each class counts equally. Digits uses accuracy, while the Wisconsin diagnostic task measures how well the model ranks cases with ROC AUC. These runs exercise the workflow across formats. The Wine holdout had only 45 examples, so its perfect score needs that context.



Sources

Package folder: AIAA3102-SuperAgent
evidence/transfer-scores.json

## 9. How DeepSeek shaped the search

DeepSeek had a specific job. After each trial, it received training-side feedback and chose the next model family available to the agent. All six proposals were trained and scored, including a text model on headlines and CatBoost on coupons. None displaced the primary winner. The six calls cost about four thousandths of a yuan. The larger headline estimate comes from accounting for the local Qwen encoder.



Sources

Run folder: 运行记录/20261203-185802-750756
headline/reserve/events.jsonl
coupon/reserve/events.jsonl
headline/reserve/receipts.jsonl
coupon/reserve/receipts.jsonl
usage.sqlite3

## 10. Project delivery and the unseen task

On the demonstration PC, open the desktop launcher to train both tasks. For a quick preflight, run it with --verify. The packaged scorecard records public validation. Each fresh run writes its own two prediction files, model locks and campus receipts. When the unseen task arrives, use its own instructions and submit the predictions and logs within 24 hours.


Sources

Demo folder: D:/AIAA3102-研究指南/aiaa3102final
aiaa3102final.cmd
运行说明.txt
运行记录/20261203-185802-750756/本次结果.json
