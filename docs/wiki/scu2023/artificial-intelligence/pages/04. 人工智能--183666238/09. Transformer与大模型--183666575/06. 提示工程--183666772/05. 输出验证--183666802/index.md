---
title: "05. 输出验证"
confluence_page_id: 183666802
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666802
version: 1
updated_at: 2026-07-05T14:33:30.611Z
---
使用生成模型构建的系统和应用最终可能会投入生产。此时，验证和控制模型的输出就变得非常重要，这样可以防止应用出现故障，并创建一个稳健的生成式AI应用。

验证输出的原因可能包括如下几种。

**结构化输出**

默认情况下，大多数生成模型创建的是自由形式的文本，除了自然语言定义的结构外，不遵循特定的结构。某些用例需要其输出按特定格式（如JSON）进行结构化。

**输出的有效性**

即使我们允许模型生成结构化输出，它仍然可以自由生成其内容。例如，当要求模型在两个选项中输出其中之一时，它不应该创造第三个选项。

**伦理**

一些开源生成模型没有防护机制，生成的输出没有考虑安全或伦理因素。例如，一些应用场景可能要求输出不能包含不文明用语、个人身份信息、偏见、文化刻板印象等。

**准确性**

许多用例要求输出符合某些标准或性能，目的是仔细检查生成的信息是否事实准确、连贯、没有幻觉。

控制生成模型的输出并非易事（就像我们探讨过的top_p和temperature等参数一样）​。我们需要改造这些模型，才能使其生成符合特定准则的输出。

通常有三种控制生成模型输出的方法。

**示例**

提供多个预期输出的示例。

**语法**

控制词元选择过程。

**微调**

在包含预期输出的数据上对模型进行微调。在本节中，我们将介绍前两种方法。第三种方法（模型微调）将留到第12章，届时我们将深入探讨微调方法。

## 一、提供示例

修复输出的一个简单直接的方法是向生成模型提供预期输出的示例。正如我们之前探讨的，少样本学习是一种有助于指导生成模型输出的有效技术。这种方法也可以推广至指导输出的结构。

例如，我们希望生成模型为角色扮演游戏创建角色简介。我们先不使用任何示例：


```text
# 零样本学习：不提供示例
zeroshot_prompt = [
    {"role": "user", "content": "Create a character profile for an RPG game in JSON format."}
]
# 生成输出
outputs = pipe(zeroshot_prompt)
print(outputs[0]["generated_text"])

 ```json
{
   "characterProfile": {
     "name": "Eldrin Stormbringer",
     "class": "Warlock",
     "race": "Half-Elf",
     "age": 27,
    "gender": "Male",
     "alignment": "Chaotic Good",
     "background": "Rogue",
     ...
     },
     "attributes": {
       "strength": 10,
       "dexterity": 17,
       "constitution": 12,
       "intelligence": 12,
       "wisdom": 10,
       "charisma":
```


这个被截断的输出不是有效的JSON，因为模型在开始生成charisma（魅力）属性后就停止了词元生成。此外，我们可能不想要某些特定的属性。对此，我们可以为模型提供一些示例来说明预期的格式：


```text
# 单样本学习：提供输出结构示例
one_shot_template = """Create a short character profile for an RPG game. Make sure to only use this format:
{
  "description": "A SHORT DESCRIPTION",
  "name": "THE CHARACTER'S NAME",
  "armor": "ONE PIECE OF ARMOR",
  "weapon": "ONE OR MORE WEAPONS"
}
"""
one_shot_prompt = [
    {"role": "user", "content": one_shot_template}
]
# 生成输出
outputs = pipe(one_shot_prompt)
print(outputs[0]["generated_text"])


{
  "description": "A cunning rogue with a mysterious past, skilled in stealth and deception.",
  "name": "Lysandra Shadowstep",
  "armor": "Leather Cloak of the Night",
  "weapon": "Dagger of Whispers, Throwing Knives"
}
```


模型完美地遵循了我们给出的示例，输出更加一致。这证明了少样本学习的重要性，它不仅可以改进输出的内容，还能改进其结构。需要注意的是，模型输出是否遵循指定的格式仍然取决于模型本身。有些模型比其他模型更善于遵循指令。

## 二、语法：约束采样

少样本学习有一个很大的缺点：我们无法明确地阻止生成某些输出。虽然我们引导模型并给出指令，但它可能仍然不会完全遵循。

为此，一些用于约束和验证生成模型输出的软件包迅速面世，如Guidance、Guardrails和LMQL。在某种程度上，它们利用生成模型来验证自己的输出，如图6-19所示。生成模型将输出作为新的提示词，并尝试基于一些预定义的规则进行验证。

![](https://wiki.suncaper.net/download/attachments/183666802/image-2025-7-10_21-59-44.png?version=1&modificationDate=1783262010660&api=v2)

同样，如图6-20所示，这种验证过程也可以用于控制输出的格式。因为我们已经知道它应该如何构建，所以可以自己生成部分格式。

![](https://wiki.suncaper.net/download/attachments/183666802/image-2025-7-10_22-6-18.png?version=1&modificationDate=1783262010652&api=v2)

这个过程可以更进一步，我们不必在生成完输出后再验证，而是可以在词元采样过程中进行验证。在采样词元时，我们可以定义一些LLM在选择下一个词元时应遵循的语法或规则。例如，如果我们在提示词中要求模型在执行情感分类时仅返回positive、negative或neutral（正面、负面或中性）​，它可能仍会返回其他内容。如图6-21所示，通过约束采样过程，我们可以让LLM只输出我们感兴趣的内容。注意，这仍然会受到top_p和temperature等参数的影响。

![](https://wiki.suncaper.net/download/attachments/183666802/image-2025-7-10_22-6-42.png?version=1&modificationDate=1783262010645&api=v2)

让我们用llama-cpp-python来说明这种现象，这是一个类似transformers的库，我们可以用它来加载语言模型。它通常用于高效加载和使用压缩模型（借助量化，参见第12章）​，但我们也可以用它来应用JSON语法。我们加载本章中一直在用的模型，但使用一个不同的格式，即GGUF。llama-cpp-python需要这种格式，它通常用于压缩（量化）模型。

由于我们要加载一个新模型，建议重启Python环境。这将清除任何先前的模型并清空内存与显存。你也可以运行以下代码来清空：


```text
import gc
import torch
del model, tokenizer, pipe
# 清空内存与显存
gc.collect()
torch.cuda.empty_cache()
```


现在我们已经清空了内存与显存，可以加载Phi-3了。我们将n_gpu_layers设置为-1，表示我们希望模型的所有层都在GPU上运行。n_ctx指的是模型的上下文长度。repo_id和filename指向模型所在的Hugging Face仓库：


```text
from llama_cpp.llama import Llama
# 加载Phi-3
llm = Llama.from_pretrained(
    repo_id="microsoft/Phi-3-mini-4k-instruct-gguf",
    filename="*fp16.gguf",
    n_gpu_layers=-1,
    n_ctx=2048,
    verbose=False
)
```


要使用内部的JSON语法生成输出，我们只需要将response_format指定为一个JSON对象。在底层，它会应用JSON语法来确保输出符合该格式。为了说明这一点，我们要求模型用JSON格式创建一个用于角色扮演游戏《龙与地下城》(Dungeons & Dragons)的角色：


```text
# 生成输出
output = llm.create_chat_completion(
    messages=[
        {"role": "user", "content": "Create a warrior for an RPG in JSON for mat."},
    ],
    response_format={"type": "json_object"},
    temperature=0,
)['choices'][0]['message']["content"]
```


为了检查输出是否真的是JSON格式，我们可以尝试将其作为JSON处理：


```text
import json
# 格式化为JSON
json_output = json.dumps(json.loads(output), indent=4)
print(json_output)


{
    "name": "Eldrin Stormbringer",
    "class": "Warrior",
    "level": 10,
    "attributes": {
        "strength": 18,
        "dexterity": 12,
        "constitution": 16,
        "intelligence": 9,
        "wisdom": 14,
        "charisma": 10
    },
    "skills": {
        "melee_combat": {
            "weapon_mastery": 20,
            "armor_class": 18,
            "hit_points": 35
        },
        "defense": {
            "shield_skill": 17,
            "block_chance": 90
        },
        "endurance": {
            "health_regeneration": 2,
            "stamina": 30
        }
    },
    "equipment": [
        {
            "name": "Ironclad Armor",
            "type": "Armor",
            "defense_bonus": 15
        },
        {
            "name": "Steel Greatsword",
            "type": "Weapon",
            "damage": 8,
            "critical_chance": 20
        }
    ],
    "background": "Eldrin grew up in a small village on the outskirts of a
war-torn land. Witnessing the brutality and suffering caused by conflict, he
dedicated his life to becoming a formidable warrior who could protect those
unable to defend themselves."
}
```


输出已正确格式化为JSON。这让我们能够更有信心地在需要输出遵循特定格式的应用中使用生成模型。
