---
title: "04. 命名实体识别"
confluence_page_id: 183666913
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666913
version: 1
updated_at: 2026-07-05T14:33:32.624Z
---
在本节中，我们将深入探讨如何为命名实体识别(NER)任务微调预训练的BERT模型。与对整个文档进行分类不同，这一过程能够对单个词元或单词进行细粒度分类（如人名、地点等）​。当处理敏感数据时，这对去标识化与匿名化任务尤为实用。命名实体识别与本章开头讨论的文档分类任务有相似之处，关键的区别体现在数据预处理和分类方式上。由于我们的目标是对单个单词而非整个文档进行分类，在数据预处理阶段必须充分考虑这种细粒度特征。图11-18直观地展示了这种词级分类方法。

![](https://wiki.suncaper.net/download/attachments/183666913/image-2025-7-13_13-58-37.png?version=1&modificationDate=1783262012670&api=v2)

微调预训练的BERT模型所采用的架构与文档分类任务中的架构相似，但分类机制存在本质差异。此时模型不再依赖词元嵌入的聚合或池化操作，而是直接对序列中的每个词元进行预测。需要特别说明的是，我们的词级分类任务并非作用于完整单词，而是针对构成单词的各个词元进行分类。图11-19清晰地呈现了这种词元级分类机制。

## 一、数据准备

本示例采用英文版的CoNLL-2003数据集。该数据集涵盖人名、组织、地点、其他实体及非实体等类别，共包含约14000个训练样本。


```text
# 用于命名实体识别的CoNLL-2003数据集
dataset = load_dataset("conll2003", trust_remote_code=True)
```


在研究该示例数据集的过程中，我们还发现了其他一些值得分享的数据集。wnut_17数据集聚焦于新兴和罕见实体的识别任务，这类实体往往更难以识别。此外，tner/mit_movie_trivia和tner/mit_restaurant数据集也颇具研究价值。tner/mit_movie_trivia用于识别演员、情节与配乐等实体，tner/mit_restaurant则专注于设施、菜品及菜系等实体的识别。

我们通过具体示例来观察数据组织结构：


```text
example = dataset["train"][848]
example

{'id': '848',
 'tokens': ['Dean',
  'Palmer',
  'hit',
  'his',
  '30th',
  'homer',
  'for',
  'the',
  'Rangers',
  '.'],
 'pos_tags': [22, 22, 38, 29, 16, 21, 15, 12, 23, 7],
 'chunk_tags': [11, 12, 21, 11, 12, 12, 13, 11, 12, 0],
 'ner_tags': [1, 2, 0, 0, 0, 0, 0, 0, 3, 0]}
```


该数据集为句子中的每个单词提供了标签。这些标签存储于ner_tags字段中，对应以下实体类型：


```text
label2id = {
    "O": 0, "B-PER": 1, "I-PER": 2, "B-ORG": 3, "I-ORG": 4,
    "B-LOC": 5, "I-LOC": 6, "B-MISC": 7, "I-MISC": 8
}
id2label = {index: label for label, index in label2id.items()}
label2id


{'O': 0,
 'B-PER': 1,
 'I-PER': 2,
 'B-ORG': 3,
 'I-ORG': 4,
 'B-LOC': 5,
 'I-LOC': 6,
 'B-MISC': 7,
 'I-MISC': 8}
```


这些实体对应特定类别：人名(PER)、组织(ORG)、地点(LOC)、其他实体(MISC)和非实体(O)。注意，这些实体的前缀为B（表示起始）或I（表示内部）​。当两个连续的词元属于同一个短语时，起始词元使用B标记，后续词元则用I标记，表明它们属于同一个实体，而不是独立存在。

图11-20直观地展示了这一过程。由于Dean被标记为短语的开头，Palmer被标记为短语的一部分（后面没有其他标记，代表Palmer同时是短语的结尾）​，因此我们可以判定Dean Palmer是一个完整的人名，Dean和Palmer并不是两个独立的人名。

![](https://wiki.suncaper.net/download/attachments/183666913/image-2025-7-13_14-3-9.png?version=1&modificationDate=1783262012661&api=v2)

我们的数据已经过预处理并被拆分成单词，但尚未被转换为词元。为此，我们将使用本章始终沿用的预训练模型bert-base-cased的分词器对其进行进一步分词处理，从而得到词元。


```text
from transformers import AutoModelForTokenClassification
# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
# 加载模型
model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-cased",
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
)
```


下面看一下分词器如何处理我们的示例：


```text
# 将单个词元拆分成子词元
token_ids = tokenizer(example["tokens"], is_split_into_words=True)["input_ids"]
sub_tokens = tokenizer.convert_ids_to_tokens(token_ids)
sub_tokens


['[CLS]',
 'Dean',
 'Palmer',
 'hit',
 'his',
 '30th',
 'home',
 '##r',
 'for',
 'the',
 'Rangers',
 '.',
 '[SEP]']
```


正如我们在第2章和第3章中所学，分词器会添加[CLS]和[SEP]等特殊词元。值得注意的是，homer这个单词被进一步拆分为home和##r两个子词元。这引发了一个技术挑战：由于标注数据是基于完整单词而非子词元构建的，我们需要在分词过程中将原始标签与对应的子词元进行对齐。

以带B-PER标签（表示人名）的Maarten为例，当该词被分词器拆分为Ma、##arte和##n这三个子词元时，若简单地沿用原标签会导致错误——三个子词元都会被误判为独立的人名。当一个实体被拆分成多个词元时，首个词元应该带B（表示起始）标签，而接下来的词元应该带I（表示内部）标签。

因此，首个子词元Ma保留B-PER标签以表示短语的起始，后续的##arte和##n则使用I-PER标签以表示它们同属于一个短语。这一对齐过程如图11-21所示。

![](https://wiki.suncaper.net/download/attachments/183666913/image-2025-7-13_14-6-22.png?version=1&modificationDate=1783262012653&api=v2)

为此，我们创建了align_labels函数，该函数在完成文本分词的同时动态调整标签，使其与子词元对齐。


```text
def align_labels(examples):
    token_ids = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True
    )
    labels = examples["ner_tags"]
    updated_labels = []
    for index, label in enumerate(labels):
        # 将词元映射到它们各自的单词
        word_ids = token_ids.word_ids(batch_index=index)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            # 新单词的开始
            if word_idx != previous_word_idx:
                previous_word_idx = word_idx
                updated_label = -100 if word_idx is None else label[word_idx]
                label_ids.append(updated_label)
            # 将特殊词元标记为-100
            elif word_idx is None:
                label_ids.append(-100)
            # 如果标签是B-XXX，我们将其改为I-XXX
            else:
                updated_label = label[word_idx]
                if updated_label % 2 == 1:
                    updated_label += 1
                label_ids.append(updated_label)
        updated_labels.append(label_ids)
    token_ids["labels"] = updated_labels
    return token_ids
tokenized = dataset.map(align_labels, batched=True)
```


通过观察示例可以发现，我们在[CLS]和[SEP]词元中额外添加了特殊标签(-100)。


```text
# 原始标签和更新后标签的区别
print(f"Original: {example["ner_tags"]}")
print(f"Updated: {tokenized["train"][848]["labels"]}")

Original: [1, 2, 0, 0, 0, 0, 0, 0, 3, 0]
Updated: [-100, 1, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, -100]
```


现在，我们已经完成了词元化并与标签对齐，接下来需要确定评估指标的定义方式。这与之前的任务有所不同：在此前的场景中，每个文档仅需生成一个预测结果，而当前的词元化任务要求为每个词元生成相应的预测。

为此，我们将使用Hugging Face的evaluate工具包构建一个compute_metrics函数，该函数能够在词元粒度上评估模型性能。这种细粒度的评估机制将帮助我们更精确地分析模型对文本结构的理解能力。


```text
import evaluate
# 加载序列评估器
seqeval = evaluate.load("seqeval")
def compute_metrics(eval_pred):
    # 生成预测结果
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=2)
    true_predictions = []
    true_labels = []
    # 文档级循环
    for prediction, label in zip(predictions, labels):
      # 词元级循环
      for token_prediction, token_label in zip(prediction, label):
        # 忽略特殊词元
        if token_label != -100:
          true_predictions.append([id2label[token_prediction]])
          true_labels.append([id2label[token_label]])
    results = seqeval.compute(
    predictions=true_predictions, references=true_labels
)
    return {"f1": results["overall_f1"]}
```


## 二、命名实体识别的微调

我们即将完成准备工作。与DataCollatorWithPadding不同，此处需要一个能够处理词元级分类任务的数据整理器——DataCollatorForTokenClassification。


```text
from transformers import DataCollatorForTokenClassification
# 词元分类数据整理器
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
```


至此，我们完成了模型的加载工作，后续步骤与本章先前介绍的训练流程基本一致。我们需要通过定义包含特定参数的训练器来完成调优并实例化一个Trainer对象。


```text
# 用于参数调优的训练参数
training_args = TrainingArguments(
   "model",
   learning_rate=2e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=16,
   num_train_epochs=1,
   weight_decay=0.01,
   save_strategy="epoch",
   report_to="none"
)
# 初始化训练器
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)
trainer.train()
```


接下来，我们对新构建的模型进行评估：


```text
# 在测试数据上评估模型
trainer.evaluate()
```


最后，我们保存训练好的模型并将其应用于推理流程。通过这种方式，我们既可以调阅特定数据、人工检视推理过程的中间结果，又能系统地验证输出内容是否符合预期。


```text
from transformers import pipeline
# 保存我们的微调模型
trainer.save_model("ner_model")
# 在微调模型上运行推理
token_classifier = pipeline(
    "token-classification",
    model="ner_model",
)
token_classifier("My name is Maarten.")

[{'entity': 'B-PER',
  'score': 0.99534035,
  'index': 4,
  'word': 'Ma',
  'start': 11,
  'end': 13},
 {'entity': 'I-PER',
  'score': 0.9928328,
  'index': 5,
  'word': '##arte',
  'start': 13,
  'end': 17},
 {'entity': 'I-PER',
  'score': 0.9954301,
  'index': 6,
  'word': '##n',
  'start': 17,
  'end': 18}]
```


在句子"My name is Maarten."中，Maarten及其子词元被正确地识别为人名。
