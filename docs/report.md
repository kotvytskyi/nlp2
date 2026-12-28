## Goal

Fine-tune a large language model for Ukrainian grammatical error correction that outputs the
complete Ukrainian text while preserving its meaning, facts, and style.

## EDA

### Motivation
Have to know what's the business problem in details as well as technical details about the dataset

### Description
I reviewed a 100 of samples, categorized them with the classes provided by the dataset authors and conducted basic data analysis.

### Deliverables
![notebook](../notebooks/eda.ipynb)

### Interpretation
Documents are ranging from short, few sentance dialogs, excerpts from book (e.g Master and Margarita) or long wiki-style multi paragraph texts. 

![alt text](image-1.png)

9 out of 10 documents contain punctuation and spelling errors. While other problems are less represented. This might cause problems, but it might be too early to make conclusions because classes complexity will also influence the results. e.g i speculate and would expect Gender or Case to be easy fixes because dependant words will either be placed somewhere nearby or it's gonna be the same word. Contrary, tense might be harder to catch properly because sentances might be distance from each other.    

There are quite some edits that represent russian language influence on ukrainian language, e.g 
```але додому приїхати в петербуржському костюмі.```
vs 
```але додому приїхати в петербурзькому костюмі.```

I can assume there are quite a number of such cases and it would be difficult to teach this behavior given the small dataset and complexity of the task. Seems to me that such cases might be baked into Qwen as knowledge... 

### Conclusion

I've added edits classes to make the error analysis easier.

I'll proceed with measuring the baseline and subsequent error analysis to understand the problem better. Currently it seems realistic to solve the puncuataion, partially spelling and case problems and seems challenging to solve the rest, given how influenced might be by russian language and the small amount of data available. 
Also it's currently unclear how to verify if the model output doesn't effect meaning, facts and style.

## Experiment 1: baseline

### Motivation
I want to understand baseline performance of Qwen3-4B-Instuct and review most common mistakes

### Description
80-20 stratified split, ensuring class distirbution, running on Modal.com infrastructure and manual error analysis.

### Deliverables
[Prepare data](../notebooks/01_baseline/prepare_data.ipynb)

[Predict](../notebooks/01_baseline/predict.ipynb)

[Score](../notebooks/01_baseline/score.ipynb)


```
                            errors fixed recall
Punctuation                 1937   1055  0.544657
Spelling                    1071    239  0.223156
G/Case                       323     32  0.099071
G/UngrammaticalStructure     127      9  0.070866
G/Gender                      76     13  0.171053
G/Prep                        67      1  0.014925
G/Conjunction                 54      4  0.074074
G/Number                      44      2  0.045455
G/VerbVoice                   28      0  0.000000
G/Other                       22      1  0.045455
G/PartVoice                   17      0  0.000000
G/Tense                       17      0  0.000000
G/Comparison                  15      0  0.000000
G/Aspect                      11      0  0.000000
G/Particle                     9      2  0.222222
G/VerbAForm                    4      0  0.000000
```

### Interpretation
Results are low as expected. f1 is 0.35 and overall recall is below 0.1 for almost all of the classes except punctuation, gender and spelling.
The model knows how to use simple rules such as adding commas, replacing '-' with '—', but misses heavily on everything else and hallicupantes a lot, e.g misuses the words 'печія' and 'печінка', 'вихідна' and 'вихід', also shortens where unnecessary, etc.  

### Conclusions
Now as I have a baseline and understand what are the typical errors, I'll proceed with basic fine tuning to see how much performance can I get from it.

## Experiment 2: Lora r16

### Motivation
I would like to fine tune the model and review what kind of errors will be gone after it so that I understand what kind of capabilities will be available for the model once it's tuned.
I expect the number of false positives to be decreased as the model will understand what's expected and welcomed and what's prohibited. e.g it might stop adding extra formatting such as '**' to the paragraph headers, expanding abbreviations, changing slang/surzhyk when it appears in the qouted dialogs, etc.
While I expect russian/english influence such as 'сервірування столу' -> 'сервіс столу' to say and still don't expect grammar to be handeled properly beacuse the dataset contains few of such examples.

### Description
I'll fine tune with the default setup provided in the task materials. Lora params: rank: 16, lora_dropout: 0.05, alpha: 32, epoch: 1

### Deliverables
[Finetune](../notebooks/02_lora/train.ipynb)
[Score](../notebooks/02_lora/score.ipynb)

### Interpretation
Precision improved from 0.35 to 0.73 because the model understood the assignment better and stopped producing false positives by changing formatting(unnessesary punctuation changes, new lines) or correcting slang words in the dialogs. Case is handled a bit better as well.

| base | tuned |
|---|---|
| ![base 1](<Screenshot 2026-12-27 at 17.12.34.png>) | ![tuned 1](<Screenshot 2026-12-27 at 17.12.36.png>) |
| ![base 2](<Screenshot 2026-12-27 at 17.13.30.png>) | ![tuned 2](<Screenshot 2026-12-27 at 17.13.34.png>) |
| ![base 3](<Screenshot 2026-12-27 at 17.47.30.png>) | ![tuned 3](<Screenshot 2026-12-27 at 17.47.36.png>) |

```
                            errors  fixed    recall
Punctuation                 1937   1136  0.586474
Spelling                    1071    244  0.227824
G/Case                       323     43  0.133127
G/UngrammaticalStructure     127      6  0.047244
G/Gender                      76      7  0.092105
G/Prep                        67      0  0.000000
G/Conjunction                 54      1  0.018519
G/Number                      44      0  0.000000
G/VerbVoice                   28      0  0.000000
G/Other                       22      2  0.090909
G/PartVoice                   17      0  0.000000
G/Tense                       17      1  0.058824
G/Comparison                  15      0  0.000000
G/Aspect                      11      0  0.000000
G/Particle                     9      3  0.333333
G/VerbAForm                    4      0  0.000000
```

### Conclusions

The model demonstrates roughly the same recall and still misses most of the grammatical errors. The main improvement was in precision, as the model learned the assignment and stopped making unnessesary edits.

## Experiment 3: Train longer

### Motivation
I want to check what gains will I have if I train the model a bit longer. It's typica to fine tune such models for 2 epochs and maybe the model will memorize the grammatical rules better if shown the same records twice. 

### Description
Same model, epoch=2

### Deliverables
[Finetune](../notebooks/03_train_longer/train.ipynb)
![alt text](<Screenshot 2026-12-27 at 17.59.46.png>)

### Interpretation
Training for longer bumped F1 insignificantly by 0,046; validation loss improvement is very concervative, thus the results.
Even though training for longer does make sense, for the sake of further experiments i'll skip it.

### Conclusions
I'll continue with a single epoch for effeciency as there are no significant gains.
I'm speculating that I need to focus the model on the specific error correction rules. As far as I understand it can be done either by providing more data or iterating on a prompt to try to retrieve the knolwedge more effectively.

## Experiment 4: Describe error classes in the prompt

### Motivation
I'm wondering if better prompting can guide a model to identify specific classes of grammatical mistakes by retriving corresponding knowledge effectively. 

### Description
Run inference on the base Qwen3-4B-Instruct model and see how prompts that enumerates classes or provides examples influence the model output. 
I'm intentionally running the experiment on a smaller sample, all samples with G/Number class present. The initial baseline experiment demonstrated that the model corrected only 2 such cases out of 44.

### Deliverables
[Predict](../notebooks/04_better_prompt/predict.ipynb)

[Score](../notebooks/04_better_prompt/score.ipynb)

### Interpretation
Naming error classes and adding examples didn't give clear improvements. I'm speculating that this happens because the model simply doesn't have enough enough knowledge about ukrainian grammar and/or cannot apply this knwoledge efficiently.

### Conclusions
Adding classes names and examples as reminders don't help. I'm not 100% clear on why, but this direction anyway doesn't sound like the most pleasible so dropping it for now.

## Experiment 5: Use more data

### Motivation
There's 10% more data available that's not being utilized because it exceeds max token limit. I want to check if adding another 100 samples improves the metrics.

### Description
I increase max_token variable and run on larger hardware to see if more data will produce better results.

### Deliverables
[Predict](../notebooks/05_use_more_data/train.ipynb)
[Score](../notebooks/05_use_more_data/score.ipynb)

### Interpretation
Insignificant F1 bump by 0.002.
Based on my observation, there are very few grammatical cases and quite some punctuation and spelling. Based on how complex the task are, it would take a lot more data to teach it.

### Conclusions
I conclude that changing the model behavior here is the task that cannot be solved with the data at hands. I tought the model to do error correction, but teaching it to understand and apply ukrainian gramma it a way harder task.

## Experiment 6: Try specialised ukrainian model

### Motivation
I'll try to finetune a model that knows ukrainian language and gramma and thus will perform better. I hope it will finally start correcting more complex grammatical errors

### Description
MamayLM-Gemma-3-12B-IT-v2.0, with the identical settings as in experiment #2.

### Deliverables
[Predict](../notebooks/06_ukrainian_model/train.ipynb)
[Score](../notebooks/06_ukrainian_model/score.ipynb)

### Interpretation
F1 raised by ~0.1 and the model started correcting more complex errors: number, gender, prep, case, UngrammaticalStructure. Conjuction class stays a challenge as well as other less represented classes. 

### Conclusions
MamayLM, as a model trained extensively on ukrainian language, demonstrates progress for error classes that are decently represented in the dataset. I suppose next steps would be to provide more samples as well as modify the prompt with a few shot examples for classes that are more complex to handle. 