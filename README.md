# hour predicting thing

something made for [hack club haggle](https://haggle.hackclub.com), it uses scikit learn to predict how many hours was spent on a project based on many many things. i just wanted to try out something i had in mind after seeing my friends being very cracked at this program. beware though my stuff is kinda vibecoded instead of hand coded cuz im a lazy bum. . ...of course, it didn't really work well lol

## wat was made

basically it guesses rougly how much time was taken to make the thing based on general numbers like 'real code lines' and commits etc, these are the yellow dots on the chart. Then another model predicts the hours that would be deflated/inflated based on less important stuff like readme word count. it generally sucks at its job but like anyways here's da results.

![what came out](image.png)

## how to run

1. you need to have `numpy`, `pandas` and `scikit-learn` installed
2. put `train.csv` and `test.csv` next to `predict.py`
3. run `python predict.py`