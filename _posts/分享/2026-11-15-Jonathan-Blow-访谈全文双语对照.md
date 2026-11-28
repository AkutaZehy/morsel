---
title: Jonathan Blow 访谈全文双语对照
date: 2026-11-15 12:00:00 +0800
categories: [日志, 杂谈]
tags: [访谈, 翻译, Jonathan Blow, 软件工程]
description: 如果 AI 解决了编程问题，为什么我的软件还是老样子？——The Students 播客 Blow × Tivy 访谈全文中英对照，一句英文一句中文。
---

> 来源：The Students 播客，Wolf Tivy × Jonathan Blow，2026-11-13，时长 1:40:55。英文底稿 = YouTube 官方转录面板（人工字幕轨，带标点与 `>>` 换手标记），抓取后去除网页标记，并合并字幕分段、去除纯附和与明显口误；中文翻译以"信达"为主。
>
> 原片 [YouTube](https://www.youtube.com/watch?v=IRK8h67ol7Q) ｜ [B站中字搬运（一摩尔炸鸡翅）](https://www.bilibili.com/video/BV1FPsE6SELR)
>
> 分节取B站搬运的 17 节中文章节名；YouTube 官方英文章节（7 章）在总览表备注。**全文共计 17 节。**
>
> 翻译：免费鸡蛋（GLM-5.3-Flash） 
>
> 校对：春眠子

## 分节总览

| # | 时间 | B站章节名 | 官方章节 | 进度 |
|---|---|---|---|---|
| 1 | 0:00 | 开场：嘉宾 Jonathan Blow 到场，聊软件的老话题 | Ch.1 pomposity | ✅ |
| 2 | 0:42 | 工程的花架子：从业者吹范式却不担后果，软件越来越烂 | Ch.1 | ✅ |
| 3 | 5:02 | 行业为何失控：早年系统简单，如今体量暴涨、经验被稀释 | Ch.2 A field with no experience（官方章界 5:22） | ✅ |
| 4 | 11:27 | 经验的代价：他讲自己从伯克利出来才发现不会做难事 | Ch.2 | ✅ |
| 5 | 13:12 | Unix 的遗产：Unix 和早期网页的旧决定至今还压着大家 | Ch.3 Unix and the landfill of decisions（官方章界 16:39） | ✅ |
| 6 | 18:59 | 安全与内核：密码计时攻击、缓存泄露，都是共享 CPU 惹的祸 | Ch.3 | ✅ |
| 7 | 23:52 | 积重难返：层层叠加的架构锁死了系统，谁也改不动 | Ch.3 | ✅ |
| 8 | 28:58 | 还有救吗：讨论这问题是否不可逆，新系统几乎没有机会 | Ch.3/4 章界（官方 33:25） | ✅ |
| 9 | 33:22 | AI 写代码：他认为 AI 写的代码质量差，只是又快又便宜 | Ch.4 AI as a search algorithm | ✅ |
| 10 | 43:01 | 复杂度的难点：大程序的难处是各部分约束相互纠缠 | Ch.4 | ✅ |
| 11 | 50:19 | 推理的假象：AI 像在推理，一问就露出漏洞 | Ch.4 | ✅ |
| 12 | 59:21 | 产出在哪里：号称提效多年，软件却没有实质进步 | Ch.5 Where is the productivity?（官方章界 59:32） | ✅ |
| 13 | 1:03:18 | 36 年没变：今天用电脑和 1990 年几乎一模一样 | Ch.5 | ✅ |
| 14 | 1:12:59 | systemd 之恶：从五行启动脚本膨胀到上百万行 | Ch.6 Forks, waste and technical debt（官方章界 1:17:17） | ✅ |
| 15 | 1:20:49 | 技术债：该停下来还债，但整个行业没有这一步 | Ch.6 | ✅ |
| 16 | 1:27:35 | AI 不是解药：AI 产出更多代码，债也更多 | Ch.6 | ✅ |
| 17 | 1:33:54 | 又一个泡沫：像历次泡沫一样，多数 AI 公司没做什么 | Ch.7 Another bubble | ✅ |

> 0:00 段为视频冷开场（正片预告），内容在 59:21 处再次出现。

## 本期金句

> 说话人 **J** = Jonathan Blow、**W** = Wolf Tivy（按转写 `>>` 换手标记归属）；时间戳为 ASR 词级近似位置，与《2026年下旬的AI协作开发》正文引语同口径；"……"表示引文有删节或相邻对答合并。

1. **J**：If you actually could do what everybody says AIs can do with code, that would just be probably the most valuable company in the world.

    "如果 AI 真能做到所有人宣称它在代码上能做到的事，那做出它的这家公司，大概就是世界上最值钱的公司。"（@0:00:06）

2. **J**：It was typical of the kind of thing that myself and my friends would grumble about all the time—which is simply that, okay, software is getting more complicated. As it becomes more complicated, it's becoming more unreliable.

    "这就是我和朋友们平时一直在抱怨的那类事，说穿了就一句话：软件越来越复杂。越复杂，就越不可靠。"（@0:01:44）

3. **J**：An engineer is somebody who understands constraints imposed by reality, and designs things taking those constraints as input, and generating a desired effect, right?

    "工程师，就是理解现实所施加的约束、并以这些约束为输入去做设计、产出预期效果的人。"（@0:02:58）

4. **J**：The failures are so common and so mundane that everybody just accepts them as this is just what computer software is.

    "故障太常见、太稀松平常了，以至于所有人都就这么接受——这就是计算机软件本来的样子。"（@0:03:57）

5. **W**：So in real engineering, like building a bridge—there's at least traditionally kind of an understanding that the engineer is liable for the results. … And so there's this built-up culture of humility and caution around designing things that are safety-critical.

    "在真正的工程里，比如修桥，传统上至少有一个共识：工程师要对结果负责。……在设计安全攸关的东西时，形成了一种根深蒂固的谦卑与谨慎文化。"（@0:04:14）

6. **J**：Video games kind of want to defeat software engineering, the discipline of software engineering. And the more fun a game is, the more that it interferes with the idea of software engineering.

    "电子游戏在某种程度上就是要打败软件工程这门学科。游戏越好玩，就越跟软件工程的理念对着干。"（@0:08:59）

7. **J**：And so as long as the field is rapidly growing, you have this thing where a small number of people know what's going on, a small number of people remember anything.

    "只要这行在快速增长，就会出现这样的局面：只有一小撮人知道发生了什么，只有一小撮人记得任何事。"（@0:12:47）

8. **J**：I don't know that that's that programmer's fault, because it's like we're living on a giant landfill where the trash just keeps layering and layering. Digging down to the bottom of that is hard.

    "这不能全怪那个程序员——我们就住在一个垃圾不断层层堆高的巨型填埋场上。要挖到最底下，太难了。"（@0:15:50）

9. **W**：But we're still living with a lot of those decisions.

    "我们至今仍活在那些决定的后果里。"（@0:16:10）

10. **W**：None of the decisions are particularly definitive or good because they were just locked in from the earliest version that worked.

    "没有哪个决定是特别明确或者特别好的——它们都是从最早'能跑起来'的版本直接锁死的。"（@0:24:40）

11. **J**：It gets bigger over time... But it also hardens over time. What's he going to do? … 

     "软件就是这样：随时间越来越大，还会随时间变硬。他还能干什么？……"（@0:24:44）

     **W**：Add another layer to the stack.

     在栈上再叠一层呗。"（@0:26:49）

13. **J**：I don't think AI is good at writing high-quality code. I just observe what it outputs and I'm like, "Yeah, this is kind of a mess." If somebody produced this code at normal human output speeds and normal human costs—like I'm paying this guy programmer salary per year—you probably wouldn't hire this guy most of the time, right? But it's the fact that it's really fast, and the fact that it's really cheap.

    "我不认为 AI 擅长写高质量代码。我看它输出的东西，就是一句'这玩意儿挺乱的'。假如有人以正常的人类速度、正常的人类成本写出这种代码——我一年付着他程序员的工资——多数情况下你根本不会雇这个人。但它快，而且便宜。"（@0:34:02）

14. **J**：They're trash except for the fact that they're correct.

    "它们除了正确一无是处。"（@0:35:31）

15. **J**：Rather than thinking about the AI as a magically intelligent creature, I'm very specifically lately thinking about it as a search algorithm that kind of gets what you mean if you're telling it what you want. And it's really good at doing really big searches really fast. But it's not good at quality of creativity in any way that I've ever seen. It's not good at judgment calls.

    "我最近的想法非常具体：别把 AI 想成有魔力的智能生物，而是把它想成一个能领会你意思的搜索算法——你说清你要什么，它就懂。它极其擅长把极大的搜索做得极快。但就我见过的一切而言，它的创造力质量不行，判断力不行。"（@0:36:13）

16. **W**：That seems to be the best place to use it. If you have really well-defined constraints, you don't really care how you get there. The system will use its incredible search process to get there, meet those constraints, but what's under the hood is like you never want to see that again.

    "这似乎就是它最好的用武之地：约束定得非常死，你不在乎怎么到达。系统会用它惊人的搜索过程满足这些约束，但引擎盖下面是什么——你永远不想再看第二眼。"（@0:39:42）

17. **J**：And so what a good programmer does is he works very hard to understand the implications, complications, and constraints, and minimize them, sure, but there's always a bunch, and they grow as the program grows. And so you build out this map of those things in your mind, and every time you're trying to do something new, you're charting your way through there.

    "好程序员做的事，就是拼命去理解这些蕴含、纠葛和约束，并且尽量减少它们——当然总有一堆，而且随程序增长。你在心里把这张地图建起来，每次要做新东西，就在图上找路。"（@0:49:27）

18. **J**：And I see approximately zero years of software advancement.

    "我看到的软件进步，大约是零年。"（@1:01:37）

19. **W**：But maybe, let me propose a kind of hypothesis here that connects to your earlier comments about the software industry as a whole. Maybe the productivity is there. It's just that something about the shape of the software industry is like you're pouring the productivity down a black hole. Something about the complexity of software, the way software builds up over time—it's like you end up doing an enormous amount of work, and somehow the results are really hard to come by.

    "我提一个假设，接上你前面关于整个软件工业的评论：也许生产力是有的，只是这个工业的某种形状，像是在把生产力倒进黑洞——软件的复杂度、软件随时间的堆积方式，结果就是你干了海量的活，而成果却不知怎么特别难产。"（@1:03:14）

20. **J**：So everyone had variants of the Unix operating system that were customized to theirs, and things were not really compatible across them and all that. … Okay. That was 1990. Now it's 2026. It's 36 years later. You sit down in front of a computer, what is it? Well, it's got some RAM that's doing protected memory. It's running some programs. You drag some windows around with the mouse.

    "每家都有自己的 Unix 变体，彼此还基本不兼容。……好，那是 1990 年。现在是 2026 年，36 年过去了。你坐到电脑前，它是什么？一块做着内存保护的内存、跑着一些程序、然后你用鼠标拖窗口。"（@1:04:18）

20. **J**：And on the one hand, it's like, okay, when you fork a system, you're doing that theoretically for a useful reason… But in reality, there's just an incredible amount of complete waste of time—just in that graph. And that happens in industry too, but I think in open source, again, there are two things that were lost over time. One is the idea or the picture and knowledge of why things are the way they are—which maybe that's always inevitably lost, right?

     "一方面，分叉一个系统理论上总有有用的理由……但现实中，光是那张图里就有不可思议的大量纯粹浪费时间。工业界也有，但开源这边，我觉得有两样东西随时间流失了。第一样是关于'这些东西为什么长成这样'的观念、图景和知识——也许这些知识总是难免会流失。（@1:18:09）

     Because that knowledge is completely dissipated out, and it's very anchoring when you know these things, and it could probably, hopefully, would lead to decisions that are a lot better...But then the other thing is...

     "因为那类知识会彻底飘散，而知道这些事是很锚定人的；希望它能带来好得多的决定。另一样是..."（@1:19:34）

     **W**：Under control.

     "‘在掌控之下’这回事。"（@1:20:07）

24. **J**：And then that extra code is all technical debt that you have to deal with in the next iteration.

    "那些多出来的代码，全部是下一轮要你还的技术债。"（@1:28:14）

25. **J**：But a certain class of programs are simple enough that they're before that threshold gets reached, and that's why a lot of people are convinced that AI's really good at this. So for example, webpages—they're just not that complicated in a computer science sense. …

    "有一类程序简单到没碰到那个阈值，这就是为什么很多人坚信 AI 特别擅长这个。比如网页——在计算机科学意义上根本不算复杂。……"（@1:29:36）

26. **W**：The fundamental picture, you don't think has improved—on the kind of quality of the software stack we're dealing with, the kind of quality of products we're dealing with.

    "根本图景没有改善——我们打交道的这套软件栈的质量、我们拿到的产品的质量。"（@1:31:37）

## 0:00 开场：嘉宾 Jonathan Blow 到场，聊软件的老话题

**J** [0:00]：

<mark>If you actually could do what everybody says AIs can do with code, that would just be probably the most valuable company in the world.</mark>

<mark>如果 AI 真能做到所有人宣称它在代码上能做到的事，那做出它的这家公司，大概就是世界上最值钱的公司。</mark>

**W** [0:16]：

I think I first got onto your work back in the 2010s, before The Witness—so, back in the days of Braid.

我最早注意到你的作品，应该是 2010 年代、《见证者》之前——也就是《时空幻境》那阵子。

You've done The Witness now, and most recently, The Order of the Sinking Star.

你后来做了《见证者》，最近又做了《沉星之序》。

Yeah. So I think some of the stuff I've been most interested in from your perspective is your opinions on software in general. And more recently, maybe AI, but also just software in general.

所以我最感兴趣的话题之一，是站在你的角度看你对软件本身的看法；最近可能再加上 AI，但根本上还是软件这件事本身。

I remember you gave a great talk—the kind of collapse of civilization, with a focus on software. And so I'd love to talk about some of that kind of stuff today.

我记得你做过一场很精彩的演讲——讲文明崩溃的那种，焦点放在软件上。所以今天很想聊聊这类话题。

## 0:42 工程的花架子：从业者吹范式却不担后果，软件越来越烂

**J** [0:54]：

It is a large topic. I'm almost not sure where to start, except to say that...

这话题太大了，我几乎不知道从哪说起，只能说……

So I gave this speech in 2019 that simultaneously a lot of people responded to at that time, because it's verbalizing something that a lot of people felt—but that also a lot of people still disagreed with, which is part of why that sort of thing hadn't been said very loudly.

2019 年我做过一场演讲，当时很多人有共鸣，因为它把许多人的感受说了出来；但同时也还有很多人不同意——这也是这类话一直没人大声说的原因之一。

<mark>It was typical of the kind of thing that myself and my friends would grumble about all the time—which is simply that, okay, software is getting more complicated. As it becomes more complicated, it's becoming more unreliable.</mark>

<mark>这就是我和朋友们平时一直在抱怨的那类事，说穿了就一句话：软件越来越复杂。越复杂，就越不可靠。</mark>

And we've got this entire—again, you have to transpose back to this time, because nowadays things are even very different, as you mentioned with the AI thing. But going back to then, before this AI explosion happened, it's like we have this software engineering industry that for decades has had what I could only characterize as a certain pomposity around software engineering techniques, paradigms, right? Whatever these are.

当然，你得把时钟拨回那个年代，因为如今情况已经大不一样——就像你提到的 AI。但回到 AI 爆发之前，几十年来的软件工程行业，一直带着一种我只能称之为"浮夸"的东西，围着各种工程技法、范式打转，随便它们叫什么。

So object-oriented programming is a thing. That's the '80s version. But it's like, oh, if you don't do object-oriented programming, you're a bad engineer, because it's designed to solve this and that and that.

面向对象编程就是一例，那是 80 年代的版本——你要是不写面向对象，你就是个烂工程师，理由是它"生来就是为了解决这个那个"。

And then in the '90s, it's like, oh, if you don't do functional programming, you're a bad engineer because this and that.

到了 90 年代又变成：你要是不写函数式，你就是个烂工程师，理由换了一套。

And there have been several variants, although because we don't have any new ideas anymore, now we're still cycling through. I mean, the functional thing comes back up every 10 years, and then there's Rust people, which—we can talk about that if you want.

中间还有好几个变种，而因为我们已经拿不出什么新想法了，现在基本还是在这几样里头打转。函数式差不多每十年回潮一次，然后还有 Rust 那批人——这个想聊也可以聊。

But in general, it's very strange, because on the one hand, what's an engineer?

但总的来说这就很奇怪。什么叫工程师？

<mark>An engineer is somebody who understands constraints imposed by reality, and designs things taking those constraints as input, and generating a desired effect, right?</mark>

<mark>工程师，就是理解现实所施加的约束、并以这些约束为输入去做设计、产出预期效果的人。</mark>

And how do you know if engineering works? Well, you must achieve the desired effect, right?

那怎么判断工程成没成？你得真的拿到预期效果，对吧。

**W** [3:16]：

Right, the performance.

对，性能这些。

**J** [3:16]：

If you build a bridge for everybody to drive across, and then they all fall into the canyon and die, maybe you shouldn't have been very pompous about your bridge engineering principles—that you argued with everybody about during the construction of that thing.

如果你修了一座桥让大家开车过去，结果所有人掉进峡谷里死了，那你大概不该对那套桥梁工程原则那么浮夸——就是施工期间你跟所有人吵来吵去的那套。

But that's exactly what software engineering has been doing year after year for decades.

而这正是软件工程几十年来的日常。

**W** [3:36]：

Yeah, you get these data breaches, performance problems.

是啊，数据泄露、性能问题，层出不穷。

**J** [3:45]：

I mean, you can't even push a button on a webpage and have something predictable happen anymore.

我是说，现在你在一个网页上按个按钮，都说不准会发生什么。

**W** [3:45]：

Yeah, sometimes.

确实。

**J** [3:53]：

<mark>The failures are so common and so mundane that everybody just accepts them as this is just what computer software is.</mark>

<mark>故障太常见、太稀松平常了，以至于所有人都就这么接受——这就是计算机软件本来的样子。</mark>

**W** [4:06]：

<mark>So in real engineering, like building a bridge—there's at least traditionally kind of an understanding that the engineer is liable for the results.</mark> And a real engineering discipline seems to have this built-up professionalism of the discipline through the engineering associations, and effectively a guild, right? That even at some times in history, there would be things like, well, the engineer has to live under the bridge for a while, right? And if the bridge collapses, the engineer goes to jail. <mark>And so there's this built-up culture of humility and caution around designing things that are safety-critical.</mark>

<mark>在真正的工程里，比如修桥，传统上至少有一个共识：工程师要对结果负责。</mark>真正的工程学科通过工程师协会、实际上相当于行会的组织，积累起了职业操守——历史上甚至有过"工程师得先在桥底下住一阵子"的说法，桥塌了，工程师要坐牢。<mark>在设计安全攸关的东西时，形成了一种根深蒂固的谦卑与谨慎文化。</mark>

And if you look at the history of the software industry, I think we had some of that in the aerospace part of software. But that hasn't trickled down into commercial software. Commercial software has been kind of Wild West the whole time. And do you think it's just that the field never found its serious foundation of legal consequences and regulation, or is it that the initial generation knew what they were doing and it's gotten worse? What accounts for this problem in software engineering?

回头看软件行业的历史，我觉得在航天软件那块我们一度有过这种东西，但它从来没有渗透到商业软件里。商业软件从头到尾都像个法外之地。你认为问题出在哪：是这一行始终没能建立起法律后果与监管的严肃地基，还是说最早那代人其实懂行、后来才越来越糟？软件工程的这个问题，根源到底是什么？

## 5:02 行业为何失控：早年系统简单，如今体量暴涨、经验被稀释

**J** [5:22]：

It's hard for me to know exactly, both because I wasn't exactly there in the early days—I'm quite young still—and also, it's just very multifactorial, I think.

确切原因我说不准：一来早期那段我没赶上——我还是个"年轻人"；二来这本来就是多重因素的事。

I do think—and anything you say, you can always turn it around and say, "But I see counter-evidence to this thing." But it's always one of those things where yes, you can have a trend and the opposite at the same time.

我确实认为（原因如下）。当然任何说法你都能反过来找反例，这类事就是这样：趋势和它的反面可以同时成立。

So one of the things that you mentioned is maybe people in the old days knew what they were doing, and I think that's true, even though there have always been some fraction of programmers who are just totally incompetent at the same time.

你刚才提到一种可能：早年的从业者知道自己在干什么。我认为是真的——尽管任何时候都有一部分程序员完全不行。

But, well, the further you go back in time, first of all, the systems were simpler. Both the computer hardware was simpler, and there wasn't a giant mound of software built up.

但越往回看，系统越简单：硬件简单，也没有堆成山的既有软件。

So if it was the 1970s and you got hired at a company, your job for the first week or month was to acclimate yourself to the software before you try to do anything with it. There probably wasn't that much to figure out.

假设回到 70 年代，你入职一家公司，头一周或头一个月的任务就是先熟悉软件再动手——那里头大概也没多少东西要弄明白。

Because things were so much simpler. In the '70s, they thought that flow charts were a reasonable way of diagramming a program. Which I don't even know if you know what that is now.

那时候的东西比现在简单太多了。70 年代的人还认为流程图是给程序画图的合理方式——我都不知道你现在还知不知道那是什么。

**W** [6:58]：

Obviously, I've heard of flow charts, but—

流程图当然听说过，但是——

**J** [6:58]：

Well, so—people don't diagram programs like that, software flow charts. Just writing if statements.

是这么回事——现在已经没人那样画程序了，软件流程图。就是一坨 if。

So they sold, when I was a kid, they sold these little templates at RadioShack where you would trace with a pencil. Here's a diamond. A diamond is like an if statement. And a circle is like something else. Logic flow charts. And like a rectangle. One line of code is essentially a polygon of some kind.

我小时候，RadioShack 还卖那种小模板，拿铅笔在上面描：菱形是条件，圆圈是另一样东西，矩形又是一样——本质上，一行代码就是一个多边形。

And nobody would take that seriously now because it doesn't scale past a certain point. But that's how simple software was then—I'm sure people at that point thought it was complicated enough.

现在没人会把那当回事，因为它撑不过某个规模。但当时的软件就简单到这个程度——我敢说当时的人都已经觉得够复杂了。

So firstly, the code that you would author right now—just as I'm showing up somewhere, what am I trying to accomplish? This is where I have to get a little bit specific.

然后首先，现在你要写的代码——假设我刚到一个地方，我要达成什么？这里我得说得稍微具体一点。

I would say that the dynamic range of that has gone up, which is to say that at the high end, it's much more complicated than it was. Like a video game now, a state-of-the-art video game—yeah, it's just huge. People have no idea. Video games are the most complex software that I know of.

我要说的是这件事的动态范围被拉大了：高端那一头比过去复杂得多。比如现在的电子游戏——最前沿的那种——就是巨大，大家根本没概念。我寻思电子游戏就是最复杂的软件。

People usually would think, oh, I'm sure medical software. Imagine something serious like space, running a rocket or something. Supercomputer software or something. No, all of that stuff is simpler. Even though I'm not saying it's less serious—yeah, I know, more serious—but it just so happens that video games—I'm just going to drop a statement that we could come back to later if you care, but just by way of explanation for why that is.

大家通常会想：总该是医疗软件吧？或者航天这种严肃的东西，火箭控制、超算软件。不对，那些都更简单。我不是说它们不重要——我知道它们更人命关天——只是碰巧，游戏……我先丢一个论断在这里，你有兴趣我们回头再展开，先解释一下为什么：

<mark>Video games kind of want to defeat software engineering, the discipline of software engineering. And the more fun a game is, the more that it interferes with the idea of software engineering.</mark>

<mark>电子游戏在某种程度上就是要打败软件工程这门学科。游戏越好玩，就越跟软件工程的理念对着干。</mark>

We can just put that on the side—okay.

这个先放一边。

**W** [9:11]：

I'll accept it for now.

我先暂时收下这个论断。

**J** [9:11]：

Because it's a little bit off topic of your main thing. Yeah. But okay, so to go back to your question, why?

这有点偏离你的主题。好，回到你的问题：为什么（软件工程越来越糟）？

Well, in addition to things used to be simpler—software has been a growing field for my entire life. Maybe that has just changed recently, I don't know.

除了"过去更简单"之外——从我记事起，软件就是个增长中的行当。也许最近刚变了，我不知道。

**W** [9:29]：

You mean in terms of the number of people getting into it?

你是说入行的人数？

**J** [9:35]：

Yeah. Just how many software engineers are there in the world, year by year? That's just been going up and up and up. It was exponential for quite a while, I'm sure.

对。世界上有多少软件工程师，逐年看？一直在涨，很长一段时间里是指数增长。

And that has a few effects. So firstly, the very obvious—where do the people come from? Usually, they're coming out of college or something like that. Or—it's a little more rare now, but if they got into software a little bit later in life, as a career change, there are various places, training programs and whatever.

这带来几个效应。最明显的一条：人从哪来？通常从学校出来；或者——现在少一点了——中途转行，走各种培训班。

So you come out of some place like that, some kind of education, and you're like, "I'm done with my education. I'm ready to sit down and do this." And, well, that means you have zero years of experience, right?

从这类地方出来，你说"我学完了，可以上手了"——这意味着你有零年经验。

And so as long as it's a growing field—if it doubles every year, then half of the people have zero years of experience. A quarter of the people have one year of experience. An eighth of the people have two years of experience.

只要这行还在快速增长——假设每年翻倍，那一半人零年经验，四分之一的人一年经验，八分之一的人两年经验。

And so that adds up to one year of experience average, I believe. I hope I didn't just make a math flub here, but yeah—it's something like that. It has some finite average, right? It's quite small. It converges to one. But it doesn't matter, the exact number doesn't matter. It converges to—not a lot of experience, actually. Because it takes a long time. Computers are complicated.

加起来平均经验大概一年——希望我没算错，反正就这个量级。它收敛到一个很小的均值，收敛到 1。具体数字不重要：实际经验就是很少，因为积累要时间，计算机又复杂。

## 11:27 经验的代价：他讲自己从伯克利出来才发现不会做难事

**J** [11:27]：

So before I went to college, I did years of programming at home on home computers, and then I went to UC Berkeley, just across the bay. And did some years of computer science—four or five years, depending on how you count. And I thought I was one of the best students. That's obviously very subjective. But then I came out of school, and I was like, "Oh, wow." Because I went to try to do hard stuff, and it was like, "Oh, I actually don't know how to do most of this."

上大学之前，我在家用电脑上写了好几年程序，然后去了湾对面的 UC Berkeley，读了几年计算机科学——算下来四五年。我以为自己是最强的那批学生——这当然很主观。但毕业一出校门我就"哦，哇"了：我去试着做难的事，才发现这里面大部分我其实不会做。

I thought I knew a lot of things, and then just suddenly... And so you start getting that actual experience, and that takes time, because there's so much to know. Probably five or six years out of college—I have some invisible, in-my-mind level of stratums of programmer; it probably was enough to kick me up a level.

我原以为自己懂很多，然后突然就……真正的经验开始积累，而这需要时间，因为要懂的东西太多了。大概毕业五六年后，我脑子里那套看不见的程序员分层，才把我抬上了一级。

But yeah, if nobody has six years of experience, you can't expect people to really know what's going on, ever. <mark>And so as long as the field is rapidly growing, you have this thing where a small number of people know what's going on, a small number of people remember anything.</mark>

但如果没有人有六年经验，你就不能指望有人真正搞懂现状。<mark>所以只要这行在快速增长，就会出现这样的局面：只有一小撮人知道发生了什么，只有一小撮人记得任何事。</mark>

Within a company, it's a well-known phenomenon, like, "Oh, that guy's been here five years. He was in the meeting when they decided to do this thing in the first place and remembers why. Why this, why that—go ask him." Or, "He wrote this code," whatever.

在公司内部这是众所周知的现象："那哥们来了五年了，当初拍板做这个东西的会他在场，他还记得为什么。这事为啥、那事为啥——问他去。"或者"这代码是他写的"，之类。

## 13:12 Unix 的遗产：Unix 和早期网页的旧决定至今还压着大家

**J** [13:15]：

But even just stuff like... So I've been around long enough that I remember—I wasn't there, for example, when the Unix operating system was being created, but I was there during the early '90s when everybody was making implementations of Unix, let me say.

再往前说点……我入行够久，记得一些事：Unix 操作系统诞生时我不在场，但 90 年代初所有人都跑来做 Unix 的实现，那阵子我在场。

Both because—in the late '80s to early '90s, you had all these workstation vendors that were making commercial versions of this stuff. But then home computers started getting more powerful, and Microsoft wasn't really giving anyone a good operating system for them—yet, right?

因为 80 年代末到 90 年代初，一批工作站厂商在出 Unix 的商业版本；同时家用电脑开始变强，而微软那时候还没给家用机一个像样的操作系统。

**W** [13:54]：

It was just DOS at that point.

那时候只有 DOS。

**J** [13:56]：

Yeah. I forget when Windows NT first came out, but that—

对。Windows NT 什么时候出的我忘了，反正——

**W** [13:56]：

NT was like '98 or something, wasn't it?

NT 大概是 98 年吧？

**J** [14:05]：

I don't know, I'm forgetting. Because I was more on the Unix side at that time.

记不清了。那会儿我更偏 Unix 阵营。

But, so there were a bunch of people who were like, "Why don't we just port Unix to home PCs?" And you had projects like NetBSD and FreeBSD, which were in a deathly war—factionated situation at all times. And then Linux, of course, is the one that sort of won—that, and it actually came along a little later, as far as I remember.

当时有一批人说："我们为什么不把 Unix 移植到家用 PC 上？"于是有了 NetBSD、FreeBSD 这些项目，彼此常年处于死敌式的派系斗争。然后当然还有 Linux——笑到最后的就是它，而且据我所知它其实出现得稍晚。

But the point being, if you're in that environment, you see all the discussions about why do people think a Unix operating system is a good idea compared to other things, and all that, right?

重点是：你在那个环境里，会看到所有那些讨论——人们为什么认为 Unix 相比其他东西是个好主意，等等。

And then the other thing around that time is, the middle of this time, like the mid-'90s, is when the web was starting. And most people have no idea what the discussions were around the web originally. It wasn't supposed to be what it is today. And then it makes sense why it's so bad now, actually. Because it wasn't designed to be the thing that it is. But nobody knows that.

那个年代中段的另一件事——90 年代中期——是 Web 的起点。大多数人根本不知道当初围绕 Web 的讨论是什么样的：它本来就没打算变成今天这个样子。所以现在 Web 这么烂其实是说得通的，它压根不是按现在这个用途设计的。但没人知道这些。

And so, what you end up with is these situations where, let's say somebody gets five, six years of experience now. They look around, they're more experienced than most of the people around them, but they just don't know a lot of this other stuff. And so then they'll have some holy war over how JavaScript is awesome or whatever.

于是就会出现这种局面：一个人有了五六年的经验，环顾四周比大多数同事资深，但他就是不知道那些更早的事。然后他就会为"JavaScript 万岁"之类的圣战跟人吵。

<mark>I don't know that that's that programmer's fault, because it's like we're living on a giant landfill where the trash just keeps layering and layering. Digging down to the bottom of that is hard.</mark>

<mark>这不能全怪那个程序员——我们就住在一个垃圾不断层层堆高的巨型填埋场上。要挖到最底下，太难了。</mark>

So for everything I just said, right—I am some version of that who doesn't know the operating systems of the 1970s and whatever, because I wasn't born, right?

而且我刚才说的这一切，我自己就是那样的人：70 年代的那些操作系统我就不知道，因为我还没出生。

**W** [16:09]：

<mark>But we're still living with a lot of those decisions.</mark>

<mark>但我们至今仍活在那些决定的后果里。</mark>

**J** [16:09]：

Yeah. Well, inherently.

对，本质上就是这样。

**W** [16:16]：

A lot of stuff we inherited from Unix, right? It seems like this—there's this increasing complexity over time, even just because the computers are getting more powerful, and—the stack just gets deeper every year. And then, a lot of this stuff is just locked in, and so you're calling it a landfill of—of concepts.

我们从 Unix 继承了一堆东西，对吧？感觉就是——复杂度随时间越堆越高，哪怕只是因为计算机越来越强，栈一年比一年深。而很多东西就这么锁死了，所以你把它叫作概念的填埋场。

**J** [16:16]：

Yeah. Well, okay, but—

对，不过——

## 18:59 安全与内核：密码计时攻击、缓存泄露，都是共享 CPU 惹的祸

**J** [16:39]：

Well, this goes back to—okay, so what is Unix? Well, it's got a particular kernel design that was simple in the early days, where the kernel managed security, and memory protection, and all of these core operating system functions. But then at the user level, which most people are familiar with—so let's stay there—there were these ideas like we're going to treat system resources like files, so you could just read a file and it would be stuff.

这要从"Unix 到底是什么"说起。它的内核设计早期相当简单：内核管安全、内存保护和这些核心的操作系统功能。而在大多数人熟悉的用户层——我们就停在这层——有一些这样的想法：把系统资源都当作文件来对待，你读一个文件，它就是内容本身。

**W** [17:07]：

Right. You just read the keyboard.

对，读键盘就是读文件。

**J** [17:08]：

That got carried a lot further over time, especially with Linux. But in the early days, that was the idea, and it's like, well, if I'm doing something interactive as a systems administrator, I can get the same information via the same interface as somebody who's writing a program, right? And that seems simpler. And you just have to remember, though, that the motivation for this was to be simple and fast and easy. And then you look at it now, and it's somehow heinously more complex than it was in those days. So the simplicity goal was lost quite some time ago, right? And so why are we doing things this way?

这个思路后来被推得很远，尤其在 Linux 上。但早期就是这个想法：如果我是个系统管理员在做交互操作，我能和写程序的人通过同一个界面拿到同样的信息——这看起来更简单。但你要记住，这么设计的初衷就是简单、快、省事。然后你看看现在，它不知怎么变得比当年凶恶地复杂。简单这个目标很久以前就丢了。那我们为什么还要这么做？

**W** [17:58]：

Kind of lock-in type stuff. What do you think is the legitimate reason?

算是某种锁死吧。你觉得正当的理由是什么？

**J** [18:06]：

Well, yeah, I mean, computers today are quite different than they were 50 years ago when Unix was invented, in a bunch of ways. They're all parallel now—and so you might try to do a different fundamental kernel architecture if you knew that.

嗯，有正当理由。今天的计算机和 50 年前 Unix 发明时已经完全不同：全是并行的。如果早就知道会这样，你可能会选一套完全不同的内核架构。

A lot of the security problems that we have—I mean, how much do we want to drill down into this stuff on a general podcast? But going way back in the day, you had one CPU, right? And people would share it. They were called time-sharing systems back in the day. Which sounds weird—it sounds like you get in and out of the chair, but technically that's actually what happens: multiple programs are getting in and out of the chair. It's like you get 10 milliseconds, you get 10 milliseconds, whatever. And all modern operating systems still do that, it's just at a much finer granularity.

我们的很多安全问题——在一档泛话题播客里要挖多深？很久以前，你只有一个 CPU，大家轮流用它，当年叫分时系统。听起来怪怪的，像是人从椅子上坐进坐出——但技术上确实如此，是多个程序在坐进坐出：你用 10 毫秒，它用 10 毫秒。所有现代操作系统仍然这么干，只是粒度细得多。

Now, that made sense when there was one CPU, but now we have all these security problems of the form—

单 CPU 时代这很合理，但现在我们有一堆这样形态的安全问题——

**W** [19:06]：

Like the Heartbleed thing.

比如 Heartbleed 那种。

**J** [19:06]：

You submitted a very classic one back in the day. I actually don't remember. I remember this as the TENEX Tiger Team anecdote, which was told to me by a professor at UC Berkeley. But when I look this up today, the information seems completely lost. But it was the original version of this, and maybe will serve to explain the problem for the more complicated ones. There was a government system. They were like, "This is totally secure." They hired some professors to, "Can you hack this? Can you figure out the password on this system? We believe it's very secure." And they did it in an hour or something.

更早还有个经典案例——说实话细节我记不清了，我记得它是"TENEX 特工队轶事"，一位 UC Berkeley 的教授讲给我听的；但今天去查，相关资料似乎完全找不到了。它就是这类问题的原始版本，或许能用来解释后来那些更复杂的。有个政府系统，他们声称"这绝对安全"，还雇了几位教授："你能黑进去吗？能破出这个系统的密码吗？我们相信它非常安全。"结果教授们一小时左右就破出来了。

And then the government's like, "What did you do?" And—a password—everyone's got 500 passwords now, which is one of the many problems, but a password is some string of gobbledygook. And this secure system had a private copy of the password. This was before modern encryption and stuff. You submit the password, and it just does a typical computer loop: is the first character the same? Is the second? Is the third? Whatever.

政府问："你们怎么做到的？"密码——现在人人手里 500 个密码，这本身就是诸多问题之一——密码就是一串天书。这个"安全"的系统里存着密码的明文副本，那是在现代加密普及之前。你提交密码，系统就做一个典型的逐字符比较循环：第一个字符相同吗？第二个呢？第三个呢？

And so you can do some stuff. So I have my garbage password that I want to guess, and this loop is going to read it, and so I'm going to set this across a page boundary. So operating systems do virtual memory, where some of your data is actually in memory and some of it's on the disk, because you only have a limited amount of memory. So you split the password where some of it's in memory and some of it isn't, and then you call the password check routine and you say, "How long did it take?" And if it took long enough, you're like, "That went across the page fault." So all of the password up until that point was correct. And so you just start that with the first character. There's only 256 possible first characters.

这里就有操作空间了。我有一串想猜的乱码密码，这个循环会去读它——那我就把它横跨在分页边界上放。操作系统有虚拟内存：你的数据一部分真在内存里、一部分在磁盘上，因为内存有限。于是我把密码切开，一半在内存一半不在，然后调用密码校验例程，看耗时。如果耗时够长——"这一步跨页了"——说明到这一位为止的密码全对。从第一个字符开始试就行，第一位也就 256 种可能。

**W** [20:57]：

Just guess it character by character.

就一位一位猜呗。

**J** [20:57]：

Actually, it's more like 70 or 80. I don't know what it was in the 1960s or whenever this was, but there's not that many first possibilities, and so you just do that until you have the whole thing. And so that was back a time when everybody was like, "Oh, wow, we have to be a lot more sophisticated about this." And so people got—password comparison algorithms don't do this naive thing anymore. They'll wait some time. Of course, passwords are encrypted now, and you don't ever store the plain text. And so typically you would do it like, I'm going to run the—

其实更像七八十种——60 年代那时候是多少我不知道——反正第一位没几种可能，就这么一位一位试到全对。那之后大家才反应过来"哦，我们得讲究多了"：密码比较算法不再做这种天真的事，会故意等一等；当然现在密码都是加密存储，明文根本不落盘。典型做法是——

**W** [21:34]：

The hash.

哈希。

**J** [21:34]：

—data munging on the password and then do a comparison separately, so there's no contamination between the things. Even so, you end up with a lot of these problems that we've seen lately, because it just can become... And I'm also speaking about this in generalities because this is not my area. I'm not a security specialist or anything. But it just becomes infinitely complicated to defend against things as the attacks become more sophisticated and subtler.

——先对密码做一层搅动，再单独做比较，两边互不污染。即便如此，最近那些问题还是会冒出来。我说得笼统，因为这不是我的领域，我不是安全专家；攻击越来越精巧、越来越隐蔽，防御的复杂度实际上是无穷的。

And so nowadays, though, you might look at the whole thing and be just like, "Does it make sense that I'm sharing a CPU with the kernel?" Because some of these attacks are like, "Oh, was the data in the fast memory cache? Did the kernel load it into the cache?" Or whatever.

所以今天你可能会看着整件事问："我和内核共用一个 CPU，这合理吗？"因为不少攻击就是这个形态："数据在不在高速缓存里？内核把它载进缓存了吗？"

**W** [22:30]：

Yeah. Well, like the Heartbleed thing, or I think it was that recent sort of unfixable bug that has hit some of these CPUs where—it's a cache collision kind of problem—where they can tell what's in there.

对，就像 Heartbleed，或者最近那个打中一批 CPU、基本修不了的 bug——缓存碰撞一类的问题，攻击者能看出缓存里有什么。

**J** [22:46]：

So whereas nowadays, if you make a consumer CPU—if you go to, I don't know, across the US how many people have Micro Center now, but it's in some states—you go there, you buy a PC. It's just like a typical gamer PC or something. There's going to be between 8 and 16 CPUs on that.

而如今你要是做一颗消费级 CPU——去 Micro Center（全美还有多少家不好说，反正有些州有）买台 PC，典型游戏机配置，里面会有 8 到 16 个 CPU。

Actually, there's way more. We can get into that.

其实远不止，这个可以展开。

**W** [23:10]：

Right, because it's all the—ancillary chips now.

对，现在还有一堆辅助芯片。

**J** [23:10]：

8 and 16 primary CPUs on that, not counting the GPU and anything else. And so you could just say, well, just the operating system just gets one of those, and you don't get to see any, and it just runs in a totally isolated thing, and then you communicate with it in a totally different way. You don't system call or trap into talking into the kernel. There's a variety of methods by which you could communicate with something remote without waiting, but you would just change that entire design of everything, and just nobody's that motivated to do that.

我说的是 8 到 16 个主 CPU，GPU 和其他东西都不算。那你完全可以说：给操作系统单独一颗，谁也别想看见它，让它在完全隔离的环境里跑，你用一套完全不同的方式跟它通信——不做系统调用、不 trap 进内核。有的是办法跟远端的东西通信还不等它。但这等于把整个设计全改了，就是没人有动力干。

## 23:52 积重难返：层层叠加的架构锁死了系统，谁也改不动

**W** [23:52]：

Well, it seems like this is the sort of consistent problem in software engineering, and maybe one of the reasons that the field has this feeling of being a big ball of mud is: once a paradigm is kind of established—like here's how we do CPUs, everything's kind of running on this old VM, sort of the C virtual machine model, we're all running Unix-like operating systems and so on—once it's established, the cost of changing is quite high, but then you're locked into those decisions, and you're not actually having any kind of iterative improvement, and instead all the so-called improvement is stacking another layer on, right? And then at some point, there's 20 layers of God knows what.

看起来这是软件工程的一个顽固问题，也许正是这行给人"一团大泥球"感觉的原因之一：一旦某个范式确立——CPU 就这么做、一切都跑在这台老 VM 上、类似 C 虚拟机的模型、大家都用 Unix 系操作系统——确立之后，改的代价极高，于是你被锁死在这些决定里，实际上不再有任何迭代改进；所有所谓的改进，都是在上面再叠一层。叠到某一步，就有 20 层鬼知道是什么的东西。

<mark>None of the decisions are particularly definitive or good because they were just locked in from the earliest version that worked.</mark>

<mark>没有哪个决定是特别明确或者特别好的——它们都是从最早"能跑起来"的版本直接锁死的。</mark>

**J** [24:42]：

Yeah. Well, and this is the thing about software: it gets bigger over time—seemingly. It's got some entropy, and growing entropy over time, inertia. But it also hardens over time. Because if you want to change something, then the more stuff there is, the more likely you have to touch that part of the program for your change to be successful.

<mark>It gets bigger over time... But it also hardens over time.</mark>

<mark>软件就是这样：随时间越来越大——看着像。但它还会随时间变硬。</mark>

因为你想改点什么，东西越多，你就越可能不得不碰程序的那个部分，改动才能成功。

And some of the software engineering tricks—well, you could say that one of the core fundamental ideas of software engineering is that you're supposed to disassociate everything from everything else, so that there are no dependencies—this part should not depend at all on the design of this part, and so forth. And in the limit, that's impossible. And so you try to keep it down. But again, the more complex your system is, the harder that is to do.

软件工程的一些技巧——可以说它的核心基本观念之一就是：把每样东西和别的东西解耦，不产生依赖——这一块完全不该依赖那一块的设计，等等。而推到极限这是不可能的，所以你只能尽量压着。但同样地，系统越复杂，这事越难做。

Well, before I get to the next part of it, I'll just say that this then in practice makes these kind of changes kind of impossible. I guess you could make a version of Linux that in reality—maybe someone's done this, again, I haven't—but it wouldn't be the good version of it, because the design of the Unix kernel is that you talk to the kernel by running an exception instruction on your CPU. And so you could do a thing where you bridge that, where that just traps into a local mini kernel that sends a network message and whatever, and the performance would be terrible and whatever. But the point being, when Linux was first released onto the internet, it was a small, sprightly operating system, where if you wanted to make this kind of change, it would be pretty easy. Relatively speaking. Now it's just completely impossible.

在说下一部分之前，先说一句：这实际上就让这类改动变得不可能。你也许能做一个这样的 Linux——现实中也许有人做过，我没做过——但不会是"好用"的版本。因为 Unix 内核的设计就是：你在 CPU 上跑一条异常指令去跟内核说话。你可以做个桥接，让它 trap 进一个本地迷你内核、由它发网络消息之类——性能会很糟。但重点在于：Linux 第一次放上互联网的时候，是个小巧轻盈的操作系统，想做这类改动相当容易——相对而言。现在则完全不可能。

**W** [26:32]：

Right. Because so much is depending on it.

对，因为太多东西压在它上面了。

**J** [26:35]：

Yeah. People can't even do much smaller things than that. And I think that actually makes this garbage accretion problem worse, because you have a young programmer, he shows up, he wants to contribute, he's got a lot of energy. <mark>What's he going to do?</mark>

对。人们连比这小得多的改动都做不了。我觉得这反而让垃圾堆积问题更糟：一个年轻程序员来了，想贡献，满身干劲——<mark>他能干什么？</mark>

**W** [26:51]：

<mark>Add another layer to the stack.</mark>

<mark>在栈上再叠一层呗。</mark>

**J** [26:51]：

You're not going to change anything fundamental about the operating system now. It's very rare.

你现在不可能去动操作系统的根本，太罕见了。

So when I was in college, there would be people who still did, "Oh, here's my file system," or whatever, that's better than the standard one. Sometimes those people run into other kinds of problems in life, and go to jail for the rest of their life, and then their file system is not...

我上大学那会儿还有这种人："看，我的文件系统"，比标准的强。有时候这种人后来在生活中遇到别的问题，坐了这辈子牢，然后他的文件系统就……没人接了。

**W** [27:28]：

Who are you thinking of there? It's so—

你想说的是谁？这么具体——

**J** [27:28]：

You could look up ReiserFS. He was at Berkeley contemporaneously—approximately. He was like a year ahead of me, or—but even that, that's incredibly rare now. And I think it's because, well, maybe the current file systems are at least pretty good.

你去查查 ReiserFS。他跟我在伯克利的年代差不多——大概比我早一届——但即便是这种事，现在也少到难以置信。我想原因大概是，现在的文件系统至少还挺好。

**W** [27:51]：

They work.

能用。

**J** [27:51]：

What are you going to do?

你还能怎样？

**W** [27:51]：

They sort of work. Yeah.

算挺能用吧。

**J** [27:54]：

You used to have a list of complaints like, "Oh, when I reboot the machine without shutting it down nicely, I lose a bunch of data." And then it's like, "Oh, now, okay, we got a better file system. Now when I reboot the machine without shutting it down, I usually get back most of my data, but I have this long recovery process when I'm starting up of like 15 minutes." And now for the most part, you really don't have these problems, and that's great. So what do you do as a programmer? And it's apparently you make a JavaScript framework that, I'm just going to say, doesn't provide any value to anyone.

以前你总有一串抱怨清单："哎，不正常关机直接重启，我丢一堆数据。"后来："行了，文件系统好了，现在不正常重启多数数据能找回来，就是启动时有个 15 分钟的漫长修复。"到现在这些问题基本没有了，挺好。那程序员还能干什么呢？显然，就是去做一个 JavaScript 框架——我就直说了——对任何人都不提供价值的东西。

But once in a while, if you win the fashion lottery, it can be the big thing that everybody uses that month, and—

偶尔，如果你中了时尚彩票，它能变成那个月人人都在用的大热门，然后——

**W** [28:32]：

It becomes another layer in the stack.

它就成了栈上的又一层。

**J** [28:41]：

Well, that's like the ultimate level of winning. Most of these, even if they're successful, they become trendy for some years and then get thrown away and forgotten about.

那简直是中奖的终极形态。这些东西大多就算成功，也不过是流行几年，然后被扔掉、被遗忘。

**W** [28:44]：

Right. Like Angular 2.

对，比如 Angular 2。

**J** [28:52]：

Sure. I was never a web programmer, but yeah.

行，我从没做过 Web 程序员，但你懂的。

## 28:58 还有救吗：讨论这问题是否不可逆，新系统几乎没有机会

**W** [28:58]：

Well, I guess the question is—is this thing irreversible? Well, first of all, is this a problem? Second of all, if it is a problem, is it irreversible? What do we expect to actually happen here? Because you're describing a process where the system gets bigger and more complex—not always in useful ways—but also more locked in every year. Does this at some point run into a collision course with reality? If the computers stop getting faster or something, or does the software engineering ecosystem get so bad that things start breaking down, it's actually actively getting worse? Or is it like, it's always kind of a mess like any ecosystem, but there's enough of a competitive dynamic that if it gets really bad, someone will come out with a new one that's better and sort of gets us back to something working. What's your prognosis on where this all goes, and how bad is it?

那问题来了：这事不可逆吗？首先，这是个问题吗？其次，如果是问题，它不可逆吗？我们预期它实际会走向哪？因为你描述的是一个系统越来越大、越来越复杂——不总是朝着有用的方向——而且每年锁得更死的过程。它最终会不会跟现实相撞？比如计算机不再变快，或者软件生态烂到开始崩坏、主动恶化？还是说，它就像任何生态一样永远有点乱，但竞争动力足够——真烂到底了，就有人做出更好的新东西，把大家带回能运转的状态？你的预判是什么，到底有多糟？

**J** [30:02]：

How bad is it is the most difficult question to answer, because I think nowadays, I don't think most reasonable software engineers would argue that software is super buggy and full of holes. Again, especially in this latest AI thing that has happened—in the past few weeks, at the time that we're recording this.

"有多糟"是最难答的问题。因为我认为如今大多数讲道理的软件工程师都不会否认：软件超级多 bug、满是洞。尤其是就在我们录制这几周发生的最新这波 AI 相关的事。

**W** [30:25]：

Cyber apocalypse.

赛博末日。

**J** [30:26]：

Yeah. There's been all sorts of bugs that people have found. And the most absurd one—just so those in the know can time this—is one of the entire very popular branches of Linux, Alpine Linux, which was founded, whatever that means, in order to be like some version of what I'm talking about, of simple and understandable and not a lot of cruft, and so you would think better engineering and whatever.

对，各种 bug 被人翻出来了。最荒唐的一个——懂行的人可以据此对出时间——是 Linux 里一个非常流行的分支 Alpine Linux。它的创立初衷（姑且这么说）就是我刚才说的那种：简单、可理解、没多少赘肉，你会以为工程做得更好。

And it just turns out, if you just type a long enough garbage password, you just get into the machine with full authority for everything.

结果呢？只要输入一个足够长的乱码密码，你就能全权进入这台机器。

**W** [31:10]：

This is some kind of buffer overflow in the—

这是某种缓冲区溢出吧——

**J** [31:15]：

Yeah. I didn't even look at what was the cause of it. But it's like, "All right, guys." And so I don't know. I think that would be the stance of most people. A lot of people who have heard me complain about these kind of issues—which maybe I even do less these days; 2019 was when this was bugging me the most. And then what I found was like, yeah, there's a small number of people who care about these kind of things. But it's not enough to turn the tide of where software is going, insofar as I can tell. Unless somebody does something miraculous and cool. What might that be? I don't know.

对，成因我都没去看，只能一句"行吧，各位"。所以我不知道，我想大多数人就是这个态度。听过我抱怨这些的人很多——可能现在我抱怨得都少了，2019 年是最烦的时候。然后我发现：关心这些事的人确实有一小撮，但就我看，不足以扭转软件的去向——除非有人做出什么奇迹般的、很酷的东西。会是什么？我不知道。

Make an actual new operating system that works better, and it would have to live in the shadows for some years, because it wouldn't—

比如真做一个更好的新操作系统，但它得在暗处蛰伏几年，因为它——

**W** [32:01]：

Yeah. It has—

对，它——

**J** [32:01]：

It wouldn't be a replacement for a consumer operating system.

它不可能直接替代消费级操作系统。

**W** [32:03]：

Yeah, because it has so far to catch up to the amount of work that—

对，因为要追的工作量差太远了——

**J** [32:12]：

Because computers are so powerful these days, you could have a little virtual machine that runs Windows programs and whatever. That's, in principle, not that hard anymore. But—

但如今计算机足够强，你可以搞个小虚拟机来跑 Windows 程序，原则上已经没那么难了。但是——

**W** [32:22]：

Like Wine.

比如 Wine。

**J** [32:22]：

Yeah. Or Valve has this thing called Proton. So their Steam Deck machine actually runs Linux, but it runs basically every Windows game on Steam very well.

对。或者 Valve 那个叫 Proton 的东西：Steam Deck 实际跑的是 Linux，但 Steam 上基本每个 Windows 游戏都跑得很好。

**W** [32:37]：

It has the Windows API, basically.

它基本是把 Windows API 实现了一遍。

**J** [32:37]：

Yeah. Which is quite complicated and all this stuff. And so that's definitely a proof of concept. And I think Proton—I don't know if they based that on Wine or if they started over, but Wine at least predates this. In the old days, Wine never worked that well, but maybe now it does.

对，那是相当复杂的一套，所以绝对算概念验证。Proton 我不知道是基于 Wine 还是重写的，但 Wine 至少更早。老 Wine 一直不太好使，也许现在好了。

**W** [32:54]：

I don't think it works that well, but that's the last I checked.

我没觉得它有多好使——不过我说的是上次检查的印象。

**J** [33:03]：

So anyway, to get back on track. What was the question?

总之拉回正轨。刚才问题是什么来着？

**W** [33:10]：

Where is it going to go? As this kind of buildup of cruft within the software ecosystem, where do we actually expect this to go?

往哪走？软件生态里这些赘肉的堆积，我们到底预期它走向哪？

**J** [33:17]：

I don't know. It's very unpredictable now. So let's bring in the AI topic, right?

不知道，现在非常难预测。所以——咱们把 AI 话题引进来吧？

**W** [33:17]：

Yeah. It's like, but come on.

对，就是这样——但你倒是说说啊。

## 33:22 AI 写代码：他认为 AI 写的代码质量差，只是又快又便宜

**W** [33:25]：

You can write software for free now. The AI is better than human-written software. How would you respond to that?

现在写软件不要钱了，AI 写得比人还好。你怎么回应这句话？

**J** [33:30]：

Well, one of those statements is—yeah. I have a very different viewpoint on the AI stuff.

这两句话里有一句——嗯，我对 AI 这套东西的看法非常不一样。

<mark>I don't think AI is good at writing high-quality code. I just observe what it outputs and I'm like, "Yeah, this is kind of a mess." If somebody produced this code at normal human output speeds and normal human costs—like I'm paying this guy programmer salary per year—you probably wouldn't hire this guy most of the time, right? But it's the fact that it's really fast, and the fact that it's really cheap.</mark>

<mark>我不认为 AI 擅长写高质量代码。我看它输出的东西，就是一句"这玩意儿挺乱的"。假如有人以正常的人类速度、正常的人类成本写出这种代码——我一年付着他程序员的工资——多数情况下你根本不会雇这个人。但它快，而且便宜。</mark>

But that, at least though, prevents a certain kind of off-the-rails mentality. There's a certain kind of magical thinking. So if you don't look at the details of what's happening at all and you're just like, "Oh, AI is good at programming. AI gets better every year. It's going to get better at programming every year. All software will be written by AI, and there won't be any human programmers. And it'll all be way better than anyone could write," and all these things. And there are quite a few serious people on the internet saying this kind of thing. I don't see evidence for that. I do see some elements of that being true in a way that could impact software quality positively, but it's more likely to go the other way.

不过这些至少挡住了一种脱轨的心态、一种魔法思维：完全不看细节，就说"AI 擅长编程，AI 每年都在变强，编程会一年比一年强，所有软件都会由 AI 来写，人类程序员会消失，而且一切都会比任何人写的好"。网上不少严肃的人就在说这种话。我看不到证据。我确实看到其中某些成分是真的、甚至可能对软件质量有正面影响，但更可能走向反面。

**W** [35:07]：

So what exactly—

那具体——

**J** [35:10]：

This is actually something I'm still actively thinking through as I'm going to state the question. But we talked about these security breaches that have been found. And another thing that I'm thinking about is these mathematical proofs that have come out lately, where—again, the actual proofs are trash.

这其实是我一边说一边还在想的问题。我们刚才聊了那些被发现的安全漏洞；我还在想的另一件事，是最近冒出来的那些数学证明——再说一遍，那些证明本身是垃圾。

**W** [35:28]：

Right. They're the unreadable—uninsightful kind of—

对，就是那种没法读的、没有任何洞见的——

**J** [35:28]：

<mark>They're trash except for the fact that they're correct. </mark>Hopefully. If they don't have a mistake—which probably most of them don't—but I'm not a real mathematician or anything like that.

<mark>垃圾——除了它们是对的这一点之外。</mark>但愿吧。假如它们没出错的话——大概大多数没出错——不过我也不是真正的数学家。

So there's something here about what AI is doing. What is fast and cheap right now? Well, it's some kind of search algorithm that is better. So in the old days, if you wanted to do a search algorithm over a large space, it was just pretty dumb: "I'm going to try this and backtrack and try this and try this," and all that.

所以 AI 到底在干什么，这里面有点东西。现在又快又便宜的是什么？是某种更好的搜索算法。过去你想在一个大空间里搜索，那玩意儿挺蠢的："试这个，回溯，再试这个、再试这个。"

<mark>Rather than thinking about the AI as a magically intelligent creature, I'm very specifically lately thinking about it as a search algorithm that kind of gets what you mean if you're telling it what you want. And it's really good at doing really big searches really fast. But it's not good at quality of creativity in any way that I've ever seen. It's not good at judgment calls.</mark>

<mark>我最近的想法非常具体：别把 AI 想成有魔力的智能生物，把它想成一个能领会你意思的搜索算法——你说清你要什么，它就懂。它极其擅长把极大的搜索做得极快。但就我见过的一切而言，它的创造力质量不行，判断力不行。</mark>

So in programming—there's just like, how do I implement this thing? What are going to be the ramifications if I do it this way versus that way? And the thing is, if you use one of these systems where it explains its thinking, it'll say, "I'm going to do this this way because this is the right trade-off," and you'll get this narrative, but you look at the output and you're like, "Good trade-offs have not been made here."

落到编程上就是：这东西怎么实现？我这么做、那么做，各自的后果是什么？问题是，你用那种会解释自己思路的系统，它会说"我这么做是因为这个权衡是对的"，给你一套说辞——但你去看产出，只会发现：好的权衡并没有发生。

**W** [37:12]：

Yeah. I've seen this. Yeah.

对，这个我见过。

**J** [37:19]：

The other thing I will say, too, is because there's always some fraction of the audience who's going to be like, "You don't know what you're talking about, man."

另外我还要说一句，因为总有一部分观众会说"你根本不懂你在说什么，老兄"。

**W** [37:19]：

It's a skill issue.

这是技术不行。

**J** [37:26]：

I think if you don't see what I'm talking about start to appear until what you're generating goes beyond a certain level of complexity. I think if you have a little loop...

我觉得，只有当你生成的东西超过某个复杂度，你才会开始看到我说的这些问题。如果你只是写个小循环……

So one thing that I used AI to generate—I needed to color some cells of a spreadsheet to give it to somebody else for some random purpose. And I don't do spreadsheets. I vaguely know some of the stuff, like the little sum-of-things here and whatever, but I don't know most of that. And this was a situation where we're going to have the code output a spreadsheet in a format called CSV, which is the most minimal thing ever that doesn't have formatting or highlighting or any of that stuff. And then let's load it into Excel, and let's run a little thing that'll format and highlight, and bold and whatever the things. And you could pretty much one-shot that, and the output that comes out looks pretty reasonable.

举个我用 AI 生成过的东西：我需要给一个电子表格的某些单元格上色，随便什么用途要交给别人。我不玩表格，只隐约知道一点求和之类的皮毛。当时的做法是：让代码输出一种叫 CSV 的表格格式——那是有史以来最简陋的格式，没有格式化、没有高亮、什么都没有——然后把它载入 Excel，再跑一个小东西去做格式化、上色、加粗。这基本可以一发过，产出的东西看着还挺像样。

But it's like 30 lines. And on the one hand, that's incredibly valuable to someone who isn't a programmer, or even to me. So Microsoft Excel is programmed in a language called Visual Basic that's been around forever. I never learned it, never wanted to learn it. Just for me to figure out everything to do this from first principles, it probably would've taken—even though I've programmed in many languages, I've made a number of languages—it probably would've taken five hours to do or something. And with the iterations that I did and all that, it probably took one hour or something. So again, we're still not talking about an infinite speedup like people talk about, and this is a rare case because how often are you learning a new programming language or whatever? But this was a context in which it was useful, it saved time. I'm going to throw this away anyway—so it's not going to be part of some system that has to be robust.

也就 30 行。一方面，这对不会编程的人来说价值巨大，对我也是。Excel 的脚本语言叫 Visual Basic，老掉牙了，我从没学过也不想学。就算我会很多门语言、写过好几门语言，要从第一性原理把这件事摸清楚，大概得花五个小时；加上我实际做的那些迭代，大概用了一小时。所以你看，这也不是人们说的那种无限加速——而且这是特例，因为你多久才学一次新语言？但在这个场景里它有用、省时间：反正我马上就要扔掉它——它不会成为某个必须健壮的系统的一部分。

**W** [39:37]：

<mark>That seems to be the best place to use it. If you have really well-defined constraints, you don't really care how you get there. The system will use its incredible search process to get there, meet those constraints, but what's under the hood is like you never want to see that again.</mark>

<mark>这似乎就是它最好的用武之地：约束定得非常死，你不在乎怎么到达。系统会用它惊人的搜索过程满足这些约束，但引擎盖下面是什么——你永远不想再看第二眼。</mark>

**J** [39:57]：

Yeah. So I use this example to just illustrate that I see how someone could have the opinion that AI is great at programming, actually. Because look, very clean 30 lines of Visual Basic. What do you want? That's great. And it is also very... It's a complete category change for someone who was previously not able to program. All that is true. At the same time, I just find myself disagreeing very strongly with a lot of these—what I would just call very extrapolative takes, very optimistic takes about AI.

对。我用这个例子恰恰想说明：我完全理解为什么有人会觉得 AI 其实很擅长编程——你看，干干净净 30 行 Visual Basic，还要怎样？很好。这对以前不会编程的人来说是彻底的类别跃迁。这些都成立。与此同时，我就是强烈不同意那些——我姑且称之为非常外推式的、非常乐观的——关于 AI 的论调。

**W** [40:55]：

Well, is it—like you read the 30-line function and you notice problems in it? Or is it just like it looked fine to you and you can't tell? Or when you use it, as it builds up complexity over time, you find that it starts to crash? What is it that you find kind of inadequate about it?

那具体是——你读了那个 30 行的函数，看出了问题？还是它看着挺好、你也看不出毛病？还是用着用着，随着复杂度上来，它开始崩？你觉得它不够格的地方到底是什么？

**J** [41:16]：

Well, okay. So a 30-line function is not really big enough to... I wouldn't call that a system, right? It's like, hey, if the spreadsheet—it's a loop, look at all the spreadsheet cells. If the name starts with this, do that, and whatever.

这么说吧。30 行的函数还不够格……我不会管那个叫系统。就是：循环、遍历所有单元格、名字以这个开头就那样处理，之类。

**W** [41:32]：

So write me a function to do this and it can do that, right?

就是"给我写个函数干这个"，它干得了，对吧。

**J** [41:37]：

Yeah. It's the sort of stuff I would've programmed when I was 12 or whatever. But as software gets bigger and more complex, the thing that makes it difficult is not really writing the program, right? Thinking like, "What should I name this variable and how long does it take me to type this line of code?" is not really the problem. The problem is that the more program that there is—and this is going to tie in with our software complexity discussion, but this is also, even if you have a very clean program, this is true—a complex program is a system, all of the pieces of which must interact with each other correctly, at minimum, or else the program doesn't run, or it does something wrong, which is not great. But also it needs to be a little bit more than correct, because it needs to run well. If it takes three days—if you click the button to order something off Amazon and you had to leave the computer frozen for three days for it to do that—

对，就是我 12 岁时就会写的那类东西。但当软件越变越大、越变越复杂，难的就不是"写程序"了。"这个变量叫什么、这行代码要敲多久"根本不是问题所在。问题是程序越多——这会接上我们后面聊的软件复杂度，而且哪怕你的程序非常干净，这也成立——复杂的程序是一个系统，它的所有部件至少必须彼此正确交互，否则程序跑不起来，或者跑出错的结果，那已经够糟了。但它还得比"正确"再多一点：它得跑得好。如果点一下亚马逊的下单按钮，电脑要冻三天才给你下单——

**W** [42:51]：

Even 10 seconds would be—

十秒都嫌久——

**J** [42:51]：

Amazon would not be a commercial giant. So there's these other kinds of problems.

亚马逊就不会是商业巨头。所以还有这些别的问题。

## 43:01 复杂度的难点：大程序的难处是各部分约束相互纠缠

Okay. So when you start a new program, you don't really have complexity problems, and that's where our 30 lines of Visual Basic comes in. You could think of that as like the start of a new program. It's small. You have a lot of freedom to decide. A spreadsheet is a little overly simplistic, but how am I going to identify the cells that I'm going to highlight? How am I going to highlight them? What abstractions am I going to use to refer to these things? You probably wouldn't have any in that case, but in a more complex problem, you would. And you just make some decisions. And then as a programmer, part of your job is to reevaluate the... Well, firstly, to make those decisions as well as you can in advance, because you're like, "Look, I know that later we're going to want to do this, and we're going to want to do that, and we're going to want to do that. And we're going to paint ourselves into a corner if I don't think very deeply about this certain issue and set things up so that this'll work later." So that is, on the one hand, a very important part of programming. It is also one of the places where programmers go crazy and do all sorts of unnecessary things, because they do all this work for stuff that doesn't matter.

好。新程序刚起步的时候没有复杂度问题——我们那 30 行 Visual Basic 就是这种情况。可以把它想成一个新程序的起点：很小，你有大量自由去决定。表格这个例子有点过于简化，但：我怎么标识要高亮的单元格？怎么高亮？用什么抽象来指代这些东西？这个场景你大概用不上抽象，但更复杂的问题里就得有。然后你要做决定。而作为程序员，你工作的一部分就是重新审视——首先是尽量在事先把这些决定做对，因为你会想："听着，我知道后面我们要做这个、要做那个、还要做那个。如果我不在某个问题上想得足够深、把结构铺好，以后我们就会把自己逼进死角。"这一方面是编程中非常重要的部分，另一方面也是程序员发疯、做各种不必要的事的地方——因为你会为根本无所谓的东西做一堆工作。

**W** [44:18]：

Yeah, it's like, well, we need to make it web scale. We need to make this...

对，就是"我们要做成 web scale""我们要把这个……"

**J** [44:18]：

All sorts of crazy stuff. All of object-oriented programming is that—in some way.

各种疯狂的东西。整个面向对象编程在某种意义上就是这么回事。

Okay. So you start, you have a lot of freedom, but you lock down some decisions, or you're like, "I can change this later, but it has a cost—I have to rewrite some code and whatever." Even worse, if you have serialized data in files or whatever, because then you can't just make changes to the program: it has to be able to load something that you wrote before.

好。起步时你有大量自由，但你会锁死一些决定，或者告诉自己"以后能改，但有代价——得重写一些代码"。更糟的是，如果你把数据序列化存在文件里，那你就不能随便改程序了：它必须还能读进你以前写的东西。

**W** [44:47]：

Data migration problems.

数据迁移问题。

**J** [44:55]：

Yeah. This might be a user's file that's on their computer at home that they'll get very angry at you if you destroy it. And so you need to understand sort of the history of these decisions. And so sometimes if you change the way something's represented, that could be costly or complex at some point, right?

对。那可能是用户家里电脑上的文件，你毁了它用户会跟你拼命。所以你得理解这些决定的历史。有时候改变某个东西的表示方式，代价会很高、很复杂。

Now, okay, so I decided that this part of the program should work in some way because that relates to this part of the program, where we're paving the way so that the operations done by this thing run well on the data provided by this thing. I'm sort of hand-waving little spheres in the air, but this is some kind of node graph that you can imagine. And just how many nodes are there in a big program? Well, there's no limit to that answer. It's just a lot. And you have some number of nodes, and they all could potentially influence each other. It'd be some line between them—piece of the program, piece of the program, line.

现在，我决定程序的这个部分要按某种方式工作，因为它关联着程序的那个部分——我们在铺路，让这个东西做的操作在那个东西给的数据上跑得顺。我在空中比划的这些小球，你可以想象成某种节点图。一个大程序里有多少个节点？这个答案没有上限，就是非常多。节点之间都可能相互影响，彼此之间有连线——程序的一块，程序的一块，一条线。

**W** [46:11]：

Yeah. This one calls this thing.

对，这一块调用那一块。

**J** [46:13]：

And then another piece of the program, and then line, line. You could have a triangle between these three pieces. If you have four pieces, you could have a six-line thing. Now, when you go to software engineering school, they say try to minimize the amount of... They would say that you're trying to decouple the pieces, and in this graph view, you'd be removing some lines, so it's not as dense of a tangled web. But there's still always going to be some lines, because parts of a system need to talk to each other and interoperate. And so you can't. Some people would say—strangely, overly ideologically or something—"If you did a good job, you should never have any problem with any decisions that you make, because if your program's well-structured, you'll never run into a..." And that's a completely nonsensical statement. It's faith in these simplified dogmas. That's, again, extrapolative, where it's like, oh, if the goal of object-oriented programming is to solve problems, then therefore if you do it well, you don't have problems. And it's like, okay, wait, you skipped over all of reality in that thing.

然后另一块，线、线。三块之间可以有三角形，四块之间六条线。你去上软件工程学校，他们会说尽量减少……他们会说你该解耦，在这张图上就是拆掉一些线，别让它织成那么密的网。但线总会剩下一些，因为系统的各部分必须对话、必须互操作——所以拆不光。有些人会说——很奇怪、过于意识形态化——"你要是做得好，你做的任何决定都不该给你带来问题，因为结构良好的程序永远不会遇到……"这话完全是胡说八道。这是对简化教条的信仰。还是那种外推：面向对象的目标是解决问题，所以只要你做得好，就没有问题。等等，你在这句话里把整个现实都跳过去了。

**W** [47:38]：

But you were saying something about how the AI kind of programming interacts with this problem of complexity over time.

不过你刚才正要说，AI 式编程怎么和这个复杂度随时间增长的问题发生关系。


**J** [47:44]：

Okay. Yes. Let's land that plane for a second. So what is a good programmer actually doing? And this is where I think part of the disagreement stems from—between people who think about it like I do, and people who just see AI outputting these reams of code and that even runs. Like, look, I got kind of a terrible video game out of this—that nobody would want to play, but I can make it. And of course, they will say, "This is as bad as it's ever going to be"—and whatever, which has some truth to it. But okay, what is a programmer doing?

好，对，先把这架飞机降落一下。一个真正的好程序员到底在干什么？分歧的根源我认为就在这里——一边是像我这么想问题的人，另一边是看到 AI 吐出一堆堆代码、而且居然能跑的人。"你看，我搞出了一个挺烂的游戏——没人想玩，但我做出来了嘛。"他们当然会说"这是它最烂的一版，以后只会更好"云云——这话有几分道理。但回到问题：程序员在干什么？

Especially as the program grows, he's trying very hard to make those different pieces of this complex system work well together. And what do you have to do to do that? You can't just look at the program text. So these little blobs—you could maybe think about that as the program text. I was meaning something more abstract, but the nodes could be like text of the program. But the connections are like interactions between things created by the text of the program. They're like implications and consequences and constraints, right?

尤其当程序长大，他在竭力让这个复杂系统的各个部件好好协同。要做到这一点需要什么？光盯着程序文本是不行的。那些小球你可以当成程序文本——我本来想说的是更抽象的东西，节点可以是程序的文本，但连线是文本所创造的物与物之间的相互作用：它们是蕴含、后果和约束。

<mark>And so what a good programmer does is he works very hard to understand the implications, complications, and constraints, and minimize them, sure, but there's always a bunch, and they grow as the program grows. And so you build out this map of those things in your mind, and every time you're trying to do something new, you're charting your way through there.</mark>

<mark>所以好程序员做的事，就是拼命去理解这些蕴含、纠葛和约束，并且尽量减少它们——当然总有一堆，而且随程序增长。你在心里把这张地图建起来，每次要做新东西，就在图上找路。</mark>

And AIs don't seem to, to me, in 2026, actually reason well enough to do that. They seem to kind of be winging it and going on vibes.

而在我看来，2026 年的 AI 并没有把推理做扎实到能干这件事的程度。它们看起来更像在即兴发挥，凭氛围糊弄。


## 50:19 推理的假象：AI 像在推理，一问就露出漏洞

But... I don't know. I'm thinking of all these different rat holes that I could go to try and explain this, but let's go back to verbal reasoning for a second, because that's one thing that a lot of people see. So, if I ask an AI, "Hey, what do you think?" We released a game a month ago. So I was doing a lot of exercises of the form, "Hey, we're going to launch this game. Here's the information about it pre-launch. What do you think the sales are going to be? Please predict sales." And it'll give you as much as you want, right?

不过……我想可以钻的兔子洞太多，挑一个大家都能看到的：回到语言推理。我问 AI"你怎么看"——我们一个月前发售了一个游戏，所以我做了很多这种练习："我们要发售这个游戏了，这是发售前的资料，你觉得销量会怎样？请预测销量。"它想给你多少就给多少。

And not just output, but it'll have reasoning like, "Okay, because of this, and I would bump this number up because of this," and, "Oh, watch out, Grand Theft Auto comes out this year," and whatever. It'll just say all these things. But then I would be like, "Okay, cool. But I feel like according to this one reason that you didn't mention, the sales should be higher." And it says, "Oh, you know what? You're right. Actually, the sales should be higher. Let me give you revised numbers exactly because of that reason that I ignored." And then I'll be like, "Oh, but wait, for this other reason that we didn't mention, shouldn't the sales be lower?" And it's like, "Oh yeah, you're totally right."

不只是输出，它还有推理的样子："因为如何如何，这个数我会调高，因为如何如何""小心，今年要出 GTA 了"云云。然后我说："挺好。但按你没提到的那条理由，销量应该更高吧？"它说："哦你知道吗，你说得对，销量确实应该更高，我给你修正后的数字，就是基于刚才那条我忽略的理由。"我再说："哎等等，按另一条我们没提的理由，是不是应该更低？"它说："对对，你完全正确。"

So obviously something resembling reasoning has happened, because the output is structured enough that it resembles reasoning to the eye. And in fact, for very basic things, it doesn't really flub anymore, like modern models, right? But when you ask it for something that's not even that complicated compared to a program—like just two pages of text about how many copies is this game going to sell in the first month? If you don't let yourself just be snowed over by the wall of text, if you actually look into how much thought actually went into this, you can very easily find holes and just jumps. Like, "Oh, I just said this because people say this," or whatever. That kind of a thing.

所以显然发生了某种"像推理的东西"，因为输出的结构工整到肉眼看着像推理。而且对很基本的问题，现在的模型确实不再翻车。但你要它做一件跟程序比起来根本不算复杂的事——就两页文字，预测这个游戏首月卖多少份——只要你别被文字墙糊一脸，认真去看这里面到底放了多少思考，你就很容易找到窟窿和跳跃："哦，这句我这么说是因为大家都这么说。"就是这种东西。

Now I don't exactly know how to square that with some of these models generating super gnarly, super deep proofs of conjectures and stuff, except maybe those are very specialized models.

我没法完全把这个和"某些模型能生成超硬核、超深的猜想证明"调和起来——除非那些是非常特化的模型。

**W** [53:12]：

Well, the way I think about that is: for problems that are reasonably well-defined, like produce a mathematical proof or disprove of this theorem—the models seem to be able to kind of check their reasoning, or check the things they've been doing against that. And because there's that well-definedness to it, it can kind of make progress and know it's made progress. But even there, you look at some of these proofs and it's like, yeah, it took 10,000 agents working for a week to do this thing that if a human was doing it, they would not have taken 10,000 weeks.

我的理解是：对那些定义得足够好的问题——比如证明或否证一个定理——模型似乎能对照着目标检查自己的推理，因为有这种良定义性，它能取得进展、并且知道自己取得了进展。但即便如此，你看其中一些证明：一万个 agent 干了一个星期干出来的事，人类去干可不会花一万个星期。

**J** [53:53]：

No. And in fact, they'll spend quite a long time going into something that is trivial and nobody really cares about.

对。而且实际上，它们还会花很长时间钻进某个根本没人在意的小事里。

Anyway, though, so to bring this back to the programming: I think people who are not serious programmers, even people who are recreational programmers or whatever, they just think, well, programming, you're just writing some more text, and obviously AIs can do that. They output text very well. But what a serious programmer is doing is really going from the text, seeing the actual decisions that were made, seeing the constraints that must be maintained throughout the program, and then just working very hard to maintain those things.

不管怎样，拉回编程。我认为不严肃的程序员——甚至是娱乐型程序员——会想：编程就是再写点文本，AI 显然会写，它文本输出得很好。但严肃的程序员做的事情，是从文本出发，看清实际做出的决定，看清必须贯穿整个程序维持住的约束，然后拼命把这些东西维持住。

And I just kind of don't... Having done this very intensely... So anytime you're a programmer and you are left to your own devices—if you're an employee of a company somewhere and they're making something boring, you might never do anything that interesting. But if you have your own home project or whatever, usually the way we learn and get better is we just keep making more sophisticated things until they're beyond our current ability. And so I think every programmer who's at least mildly ambitious has reached the edge of their ability and been like, "Oh, okay. That was gnarlier than I thought." And now, usually, hopefully, we improve every time we do that, and so it's not like it's a permanent edge of our ability. But we've seen what that looks like. It's like, "I can't track anymore all these things that I need to keep true across the program."

而我就是……干过非常多这种事的人……你做程序员，如果放任自流——比如在某家公司上班、做无聊的东西——你可能永远碰不到什么有趣的事。但如果你有自己的个人项目，我们学习变强的路径通常是：不断做更复杂的东西，直到超出当前能力。所以我认为每个稍微有点野心的程序员都撞到过自己能力的边缘，然后说"哦，好吧，这比我以为的硬核多了"。通常希望每撞一次就进步一次，所以那不是永久的边缘。但我们见过那是什么样子："我已经追踪不过来这些需要在整个程序里保持为真的东西了。"

And just based on my interactions with current models, it just seems to me like they're doing a facsimile of reasoning that is not airtight enough to do that job. And so when people make these extrapolative arguments, I kind of just don't exactly buy the argument. It's not that I think it's 100% certainty of being false, but it's just: if something is not really a matter of degree—if it's like, are you actually doing this thing, or are you not actually doing this thing? Then if you build a model that's not actually doing the thing, but it's good at pretending—

而就我与当前模型的交互而言，它们在做的事情像是一种推理的仿品，严密程度不足以胜任那份工作。所以当人们做外推论证时，我其实不太买账。倒不是说它百分之百是假的，而是：如果一件事本质上不是程度问题——你是真的在做这件事，还是没有真的在做？——那么你造了一个没有真做、但很擅长假装在做的模型——

**W** [56:29]：

And you make it better at pretending—

然后你把它的"假装"越做越好——

**J** [56:29]：

Then the extrapolative argument basically says, at some point, it'll be so good at pretending that it'll be perfect, and it essentially will be reasoning, even if you don't like the way it's implemented or something, right? And I'm not sure I could assign a probability to that being true, but I think for me, it's less than 50%.

外推论证基本上就是说：总有一天它会假装得完美到等于真的在推理——哪怕你不喜欢它的实现方式。我没法给这个命题一个概率，但对我来说，它低于 50%。

But even going to spice up the discussion a little bit, that's a claim about the future that I don't believe. So also to clarify my position there: it's not that I don't think that AI could be good at programming. Right? In terms of good meaning outputting high-quality code that I would trust to be correct, and be created by something that understands the code. If you use the word AI broadly speaking, I don't think it's impossible, but large language models as they are employed today, I don't feel are the right tool for that task, but everybody is so wowed by what they can do that they're not critical of this.

就算要给讨论添点料，这也是一个我不信的关于未来的断言。顺便澄清我的立场：我不是说 AI 不可能擅长编程——如果"擅长"指的是输出我能相信是正确的高质量代码、而且这代码出自某个理解这些代码的东西。广义地用"AI"这个词，我认为不是不可能；但以今天这种用法的大语言模型，我不觉得是干这活的正确工具，而所有人都被它能做的事震住了，以至于根本不批判它。

I think if I were to author such a system—if I were trying to create a trillion-dollar company, because if you actually could do what everybody says AIs can do with code, that would just be probably the most valuable company in the world—I would go back 10 or more years in AI history, to AlphaZero, which was a thing that DeepMind did to play Go and some other games, without being taught the rules. And that was just a different kind of a system, because it was being trained on—

我想如果由我来造这样一个系统——如果我真想建一个万亿公司，因为假如你真能做到大家宣称 AI 在代码上能做到的事，那就是世界上最有价值的公司——我会回到 AI 历史的十年前，回到 AlphaZero：DeepMind 下围棋和其他棋的那套东西，不教它规则。那是完全不同种类的系统，因为它训练于——

**W** [58:29]：

Well, it's almost exclusively trained on its own experience.

它几乎完全是用自己的经验训练的。

**J** [58:41]：

Yeah. Well, and also just on rules and the operation of rules, which is what a program is. And so maybe in the end, it doesn't make that much of a difference, but my suspicion is it does. And my suspicion is that I would try to make something that's like AlphaZero for the code, and then LLM for talking to you. Right? And then somehow you bridge them. But anyway, so there are all these claims about the present that I don't even necessarily find to be substantiated yet, right? So, for example, we're at least three years into people claiming software is better—

对，还有规则、以及规则的操作本身——程序本来就是规则的操作。所以也许到最后差别不大，但我怀疑有差别。我的猜想是：我会试着给代码造一个 AlphaZero，再配一个跟你说话的 LLM，然后想办法把两者桥接起来。总之，眼下这些关于"现状"的断言，很多在我看来都还没被证实。比如，人们宣称"软件变得更好了"至少已经三年了——

**W** [59:26]：

Yeah, vibe coding.

对，vibe coding 嘛。

## 59:21 产出在哪里：号称提效多年，软件却没有实质进步

**W** [59:32]：

Because the definition of vibe coding is you don't look at the code yourself. But I think in industry, the much more broad... I guess it depends on who you're talking about. But among software engineering companies, the modality is more like an editor with AI built in, right? And so you're looking at the code and all that, at least a lot of the time, but the AI's doing the majority of it, right? And so there have been all these claims about how it's so much better for productivity and whatever. And now, of course, the proportion of people making these kind of claims has gone up, as the models have gotten better. But I'm sitting around and I'm just like—but so software's still all really bad. I don't see software doing anything new or more powerful either. And so I just have to ask: if productivity has gone up, where is the output? Any engineer should be asking that, right?

vibe coding 的定义是你自己不看代码。但工业界更广的形态……这取决于说谁。在软件工程公司里，主流形态更像一个内置 AI 的编辑器：你还是看着代码的——至少很多时候——但大头是 AI 在写。然后就有了这一堆"生产力大幅提升"的说法，随着模型变强，说这话的人比例还在涨。可我坐着一想：软件还是那么烂啊。我也没看到软件在做什么新的、更强的事。那我只好问：如果生产力真的涨了，产出在哪？任何工程师都该这么问吧。

Because again, you're supposed to be—I have a thesis about what's happening, about what's the right way to do things or whatever. I need to validate that that's correct and that the system is working, right? If the system is working, then let's take—there are some people who will say, "It's 100X productivity" or whatever, but let's say it's only 10X more productive, which a lot of people would tell you. And let's say that started three years ago—again, because it just makes the math easy. So since 2003, and these systems started appearing, we should've had 30 years of software advancement.

因为按说你有一个论题——关于正在发生什么、正确的做法是什么——你需要验证它是对的、系统在起作用。如果起作用，那好：有人说"百倍生产力"，就算只有十倍——很多人都这么跟你讲——再假设这是三年前开始的，纯粹为了让数学好算。所以从 2023 年算起（字幕作 2003，应为口误），这些系统开始出现，我们应该已经攒下了 30 年的软件进步。

Has anyone produced 30 years of software advancement in their domain?

有人在自己的领域里拿出过 30 年的软件进步吗？

**J** [1:01:37]：

<mark>And I see approximately zero years of software advancement.</mark>

<mark>我看到的软件进步，大约是零年。</mark>

Now, so AI itself is very impressive, right? That is a legitimate advancement, right? Many advancements strung together, right? So, I don't want people to clip this and be like, "Oh, you're saying..." No. These AI systems are legitimate, fundamental technological advancements. But, as applied to actual software production and creation, really, as an external observer, I don't see any increase in anything.

先说清楚，AI 本身令人印象深刻，那是货真价实的进步——好多进步串在一起。我不想被人剪个片段出来，说"哦你的意思是……"。不是。这些 AI 系统是正经的、根本性的技术进步。但落到实际的软件生产与创造上，作为一个外部观察者，我看不到任何东西有任何增长。

**W** [1:02:22]：

Yeah. I've heard this from other people as well, right? You interact with the software you interact with, it still has just as many bugs as ever, or maybe more. Does it have new features? Well, not really, or maybe it does, and the new features are kind of weird. Do we have any fundamentally new things, in terms of software products that we're using that couldn't have previously existed? To some extent, powered by AI, you do, but it doesn't feel like an explosion in productivity from the consumer side.

这话我从别人那里也听到过：你日常用的那些软件，bug 还是那么多，或者更多。有新功能吗？谈不上，或者有，但挺怪的。我们在用的软件产品里，有没有以前根本不可能存在的全新东西？某种程度上有 AI 驱动的，但从消费者这头看，完全感觉不到生产力爆炸。

**J** [1:02:52]：

Yeah. And so that starts to put bounds. Of course, as more time goes on, this'll play out further, and you can get more accurate numbers. But let's say three years is too generous—the models weren't good enough three years ago, right? Let's say a year and a half ago, and let's say it's only 5X, right? So that's still seven or eight years of progress in the last year and a half. Which I don't like—

对，这就开始给出边界了。当然时间越长数字越准，但假设三年都算慷慨——三年前模型还不够好——那算一年半，再只算 5 倍，那过去一年半里也该有七八年的进步。我不喜欢这个结论——

**W** [1:03:14]：

<mark>But maybe, let me propose a kind of hypothesis here that connects to your earlier comments about the software industry as a whole. Maybe the productivity is there. It's just that something about the shape of the software industry is like you're pouring the productivity down a black hole. Something about the complexity of software, the way software builds up over time—it's like you end up doing an enormous amount of work, and somehow the results are really hard to come by.</mark>

<mark>但也许我提一个假设，接上你前面关于整个软件工业的评论：也许生产力是有的，只是这个工业的某种形状，像是在把生产力倒进黑洞。</mark>

<mark>软件的复杂度、软件随时间的堆积方式——结果就是你干了海量的活，而成果却不知怎么特别难产。</mark>

## 1:03:18 36 年没变：今天用电脑和 1990 年几乎一模一样

**J** [1:03:47]：

Yeah. Let's relate this back to something that I had forgotten to say about the operating system thing we were talking about before. I went to college at a really fortunate time, because home computers weren't that good yet, but we had these Unix workstations. There were all these companies competing. They thought, at that time, that the key to winning the computer market was both having the best hardware, but then having the best operating system. <mark>So everyone had variants of the Unix operating system that were customized to theirs, and things were not really compatible across them and all that.</mark>

对，接回刚才操作系统的话题，补一句我忘了说的。我上大学赶上了一个幸运的时间点：家用电脑还不行，但我们有 Unix 工作站，一堆公司在竞争。他们当时认为，赢下计算机市场的关键，一是最好的硬件，二是最好的操作系统。<mark>于是每家都有自己的 Unix 变体，彼此还基本不兼容。</mark>

I used four or five different Unixes in college, right? So Sun Microsystems actually had two. They had SunOS, which was a Unix, and then they had Solaris, which was based on System V, which back then was taken to be a very serious change, but these days it would be considered—it's the same thing, dude. And then Silicon Graphics workstations. Digital Equipment Corporation, they had a Unix operating system called Ultrix. Apollo Computer Corporation kind of had an original. They actually shipped the computer with a thing called Domain/OS running on it. And they were like, "This is not..." I actually don't know if Domain/OS really had any influences, but it was definitely not trying to be Unix. And then they were like, "Okay, nobody wants this, so we need to put Unix on top." So then they put Unix on top running through Domain/OS, and it was slower than everybody else's, and flakier, and all the things that you would expect.

我大学里用过四五种不同的 Unix。Sun 一家就有俩：SunOS 是 Unix，Solaris 基于 System V——当年这被当成天大的区别，今天看就是"哥，这是同一个东西"。然后是 SGI 工作站；DEC 有个叫 Ultrix 的 Unix；Apollo 算是原创，随机带的是个叫 Domain/OS 的东西——我不知道它到底影响了什么，但它显然没打算当 Unix。后来他们说"好，没人要这个，我们得在上面加 Unix"，于是 Unix 跑在 Domain/OS 之上，比谁都慢、比谁都飘，你能想到的全有。

<mark>But the point being, there were all these different systems, and what were they all implementing? Well, you have a computer, you have RAM, you're doing memory protection, multi-user stuff, and graphical windows on the screen, click on stuff with the mouse. Everybody was doing some very minor variant of that, right? Okay. That was 1990. Now it's 2026. It's 36 years later. You sit down in front of a computer, what is it? Well, it's got some RAM that's doing protected memory. It's running some programs. You drag some windows around with the mouse. </mark>

<mark>重点是：这么多不同的系统，它们都在实现什么？一台电脑、内存、内存保护、多用户、屏幕上的图形窗口、用鼠标点东西——所有人做的都是这东西的小小变体。好，那是 1990 年。现在是 2026 年，36 年过去了。你坐到电脑前，它是什么？一块做着内存保护的内存、跑着一些程序、用鼠标拖窗口。</mark>

It's literally the same thing 36 years later.

36 年后，一模一样的东西。

**W** [1:06:12]：

With nicer shaders.

加了点更好的着色器。

**J** [1:06:17]：

Yeah. But that's sort of the hardware—higher resolution, better color. The monitors back in those days were like—a giant cube that irradiated you constantly. I'll claim that's why I don't have hair anymore; it's because of that. But most of those things are hardware improvements. There have been some software improvements, but there haven't really been that many, in terms of fundamental improvements. And instead, there's been some dial that's been fundamentally turning toward surface-level contributions, fashion, and just adding to the pile.

对，但那属于硬件——分辨率更高、色彩更好。当年的显示器是一个不断对你放辐射的巨型立方体，我宣布我现在没头发就是因为那个。但这些基本都是硬件进步。软件也有进步，可论根本性的进步实在不多；反倒是有个旋钮一直在往"表层贡献、时尚、往堆上再加东西"的方向拧。

So okay, objectively speaking, the systems that we have today are insanely more code than the ones in the 1990s for what is essentially the same fundamental operation. Now, the systems of today do a better job at some things. They have better file systems—brought that up earlier. The operating systems do have a little bit more in the way of features. Nothing too crazy. Internet protocols existed back then, and everybody's Unix would use them and stuff. We didn't have web browsers, which is a separate whole level of junk, but that's not in the operating system mostly—except when Microsoft claims that it is, for the purposes of winning a court case that they lost. At least back then; I think they would win that case today.

客观地说，今天的系统为了本质相同的基本操作，代码量比 90 年代疯了般地多。当然今天的系统有些事做得更好：文件系统更好，前面提过；功能多了一点点，没多夸张。互联网协议当年就有，大家的 Unix 都在用。没有浏览器——那是另一层级的垃圾，而且大体不在操作系统里——除了微软为了打赢一场输掉的官司声称它在操作系统里。至少当年如此；放今天我觉得他们能赢。

**W** [1:08:06]：

Because of the Internet Explorer monopoly thing.

因为 IE 垄断那案子嘛。

**J** [1:08:13]：

Yeah. So, at some point, if you're an engineer and you care about software quality, you have to look at that and say, "Okay, I don't actually know what percentage of the lines of code that have been added are..." That's an ill-formed phrase that I just said. Some of the code—just imagine—some of the code has actually done something useful. I'm thinking really hard to try to think of something that didn't exist back then.

对。所以总有一天，如果你是工程师、在乎软件质量，你就得看着这一切说："好吧，我真不知道新增的这些行代码里有多大比例是……"我这话说得不通顺。设想——有些代码确实做了有用的事。我使劲想一个当年不存在的东西。

Okay, so this has been in Linux for probably 30 years, but not 36 years, like... Because Unix has an everything-is-a-file thing, there's a thing in Linux where you can just have a program running, and the kernel will treat it as if it's a disk or something, and everybody else would see it as a disk, but it's a user-level program. That did not exist back then. So that's one piece of functionality that you could objectively say new.

有了——Linux 里有个东西大概存在 30 年了（不满 36 年）：因为 Unix 有"一切皆文件"的理念，Linux 里可以让一个普通用户态程序跑着，内核把它当磁盘对待，别人也把它看成磁盘。当年没有这个。这是你客观上能说是"新"的一个功能。

**W** [1:09:35]：

On a Mac, you have iCloud or something. It's like a folder—you can put stuff in...

Mac 上有 iCloud 之类，像一个文件夹，可以往里放东西——

**J** [1:09:35]：

And then some of this other stuff, like security things—a lot has happened in security. But you question again how much of that is really the right way to do things. But there's some amount of utility there that's hard to judge and you could argue about. But I would claim that of this massive amount of code that's been added, most of it is actually negative utility in the following way.

然后还有其他一些，比如安全——安全领域发生了很多事，但你照样要问其中有多少是真的走对了路。多少有些效用，难以评判、可以争论。但我主张：在这些新增的海量代码里，大部分其实是负效用，方式如下。

Well, okay. I'm going to mention an industry dynamic that applies to Windows, macOS, iOS, and all this stuff. It does not apply to Linux, and yet Linux has the same complexity explosion as everything else. And so I'm just going to mention it, though it may not be fully explanatory of this whole thing. But it's well known among people who have dealt with these companies for a long time that they always have an agenda when they're doing stuff. So Microsoft, they'll send their developer evangelist with a new, "Oh, here's our new way to draw graphics," or, "Here's our whatever." And then you have meetings with them, and okay, cool. They want you to use their thing. They'll help you out. Why do they want you to use their thing?

好。我要提一个行业潜规则，适用于 Windows、macOS、iOS 这一票系统——不适用于 Linux，但 Linux 照样有和其他所有东西一样的复杂度爆炸，所以只当参考，它未必能解释全部。跟这些公司打了多年交道的人都清楚：他们做事永远夹带私货。微软会派他们的布道师来："看，这是我们画图的新方式""这是我们的什么什么"。你们开会，行，挺好——他们想让你用他们的东西，还会帮你。他们为什么想让你用？

Well, partly, in the old days, the non-dark-pattern version of this is like, look: whoever has the best product wins, usually—market—and so we want our operating system to be the best one. We want the best functionality, and that involves features, right? Secondarily, of course, actually who wins is the most popular. So if you just do a good job of talking to developers and convincing them that your thing is good, that might function in lieu of it actually being good. And Microsoft was known for being a pioneer in this category, but actually literally everybody does it now, because it's what the territory is, which is: we want new features that just work really differently from everything else—so that when you put your program on our operating system, it's attached to our operating system. It would take a lot of effort for you to rewrite this part of your program to go work on... If we convince you to do it for iOS, we don't want you bringing it to Android. And so we're going to make it hard for you to bring your thing to Android by making our APIs different, and requiring you as... You want to make money on our nice iOS platform, don't you? Or it used to be, at least, in the early days of the iPhone, prestige that you would have a thing on there. So you, as a developer, need to invest in our particular set of functions, and all this. And that's just going to make it harder for you to bring this somewhere else. And that is expressly... Companies never say this publicly, but we've all seen it many times. They all do.

一部分，早年的非黑暗套路版本是：市场上通常是产品最好的人赢，所以我们要让我们的操作系统最好，要最好的功能，功能就涉及特性。次要的当然还有：实际赢的是最流行的那个——所以只要你把开发者聊好、说服他们你的东西好，这或许可以替代"真的好用"。微软是这一类的先驱，但现在 literally 每家都在做，因为这就是这片地界：我们要的功能必须和别家完全不一样地工作——这样你的程序放上我们的操作系统，就挂在了我们的操作系统上。你要把这部分重写一遍才能去别的平台。我们说服你为 iOS 做了，就不想让你再带去 Android。所以我们会让 API 长得不一样、再要求你……你想在我们漂亮的 iOS 平台上赚钱，对吧？至少 iPhone 早期，在上面有个东西本身就是身份。于是你作为开发者要在我们这组函数上投入，而这只会让你更难把它带去别处。这一点是明摆着的——公司从来不明说，但我们全都见过无数次。家家都干。

**W** [1:12:52]：

But you're saying Linux kind of does this, too.

但你说 Linux 其实也这样？

**J** [1:12:52]：

Well, I don't know if Linux does this.

Linux 是不是这样，我不知道。

**W** [1:12:52]：

But they definitely do stuff like they generate new features where at least they don't care about how it's compatible with other things. And like the proc—the sub file system—is like you can read files that are basically kernel calls or something. I forget exactly how it works, but that's completely different from how everyone else does it, and—

但他们确实干这种事：造新特性的时候根本不在乎跟别的东西兼不兼容。比如 proc 那个子文件系统——读文件基本等于调内核调用什么的。具体机制我忘了，反正跟其他所有人的做法完全不同，而且——

**J** [1:13:29]：

So that particular feature is driven by legitimate... I don't know. Probably you could make the argument—

那个特性本身有正当动机……我说不好，也许你能论证出来——

**W** [1:13:39]：

I'm not saying it's not legitimate. It's just that it has this kind of dynamic, right? If you're writing programs that use that functionality, now it's harder to port and all this, right? And it's just because they wanted to solve that problem. They solved it in a very Linuxy way. It's different from how everyone else does it, right?

我不是说不正当，而是它有这种动力学：你要是写了用这个功能的程序，移植就更难了，等等。而这只是因为他们想解决那个问题，然后用一种非常 Linux 的方式解决了——跟其他所有人都不一样的方式。

## 1:12:59 systemd 之恶：从五行启动脚本膨胀到上百万行

**W** [1:13:58]：

Well, then you see the more political fights around things like systemd and so on, where they—

然后就到了 systemd 这类更具政治性的战场，他们——

**J** [1:14:06]：

Which, by the way—so again, because I have a very large distance from all this stuff, systemd is a canonical example of what I think is wrong with this whole thing, and you can see the growth of the thing over time. So, in early Unixes, you had a file usually called init.sh or whatever—that's just like, "This is what we do when we boot the machine." And it's got five, 10 things in it or whatever, because you want it to be configurable and customizable, but you don't want it to be super complex, because complexity is failure modes. It's more things that are harder to understand and whatever. But of course, over time, it's like, "Oh, well, we want to reboot it different."

顺带说一句——我和这些东西距离很远——systemd 正是整个问题错在哪里的教科书样本，你能看着它随时间膨胀。早期 Unix 里有个文件，一般叫 init.sh，内容就是"开机我们要干什么"，里面五条十条，因为你要可配置、可定制，但不想要超复杂——复杂就是故障模式，就是更多难懂的东西。当然，随着时间："哦，我们想要另一种重启方式。"

Even when I was in college, I think this was System V. System V init was like, let's have a standard for seven or nine different... of how much up do you want the machine to be right now? And you can boot it up to those different levels, and it's like, okay, literally nobody is going to use that amount of complexity, but because they're creating a standard. Okay, this is a pernicious thing. On the one hand, you think that creating standards provides or encourages simplicity, right? Because it's like—well, then we're not going to have 17 people doing 17 different things. They're going to implement the standard, right? But the problem is when you're defining the standard, you have to go out of your way to do everything that everybody would want to do, and so—this standard is incredibly complex, right? And this is what happens with the web, right? It's like every year, they come out with more complexity that everyone has to implement.

我上大学那会儿应该是 System V 了。System V init 搞了个标准，定义七八九种"运行级"——机器现在要"开"到什么程度？可以按不同级别引导。而实际上没人会用那种程度的复杂度，就因为"我们在定一个标准"。这事就很恶劣：一方面你以为定标准能提供或者鼓励简单——毕竟不会再有 17 个人干 17 种不同的事，大家都会实现标准。但问题是，你在定义标准的时候，必须费劲把所有人想干的事都包进去，于是这个标准复杂得难以置信。Web 就是这么回事：每年都端出新的复杂度，所有人必须实现。

But anyway, so systemd now—I forget how many lines of code it is now. Last I heard, it was certainly over 1.5 million. It went from the shell file to—

总之 systemd 现在——多少行代码我忘了，上次听说肯定超过 150 万行。从那个 shell 文件膨胀到——

**W** [1:16:04]：

Yeah, I wouldn't be surprised. A million lines.

我不惊讶，百万行了。

**J** [1:16:12]：

It was like five lines, and I don't even know. Now that I've just shipped a game and can have a Christmas break and stuff, maybe that would be good entertainment, is to go look at the source code to systemd and just be like, "What is in there?"

它当年就是五行，现在我都不知道多少行了。我刚发售完一个游戏，能放圣诞假了——也许一个好娱乐就是去翻 systemd 的源码，看看里面到底都塞了什么。

**W** [1:16:19]：

Well, it's everything. It's inserted itself into many processes within the system, right? It's not just doing init, right? It's also doing login. It's also doing messaging. It's everything, right?

它是"一切"。它把自己插进了系统里的许多进程：不光做 init，还管登录、管消息，什么都是它。

**J** [1:16:48]：

It doesn't make sense to me. Yeah.

这对我来说毫无道理。

**W** [1:16:50]：

But this is back to the hypothesis, right? It's like, okay, you don't think you've observed 30 years' worth of software progress in the last three years when we've had vibe coding. But has there been 30 years' worth of growth in the number of lines of code, like in this complexity, right? Somehow, effort in the industry doesn't result in visible progress at a fundamental level, but it certainly results in this explosion of complexity.

这就回到那个假设了：你觉得 vibe coding 这三年里没看到 30 年的软件进步——但代码行数、这种复杂度，有没有 30 年份的增长？工业界的心血在根本层面换不来看得见的进步，但确实换来了复杂度的爆炸。

**J** [1:17:17]：

Well, and I think the open source version of it is a little different. Maybe it's not the style of this session, but if you ever paste things on the screen, you could put in my favorite illustration on Wikipedia, which I forget the exact article name, but it's something like History of Linux Distributions or whatever, and there's a little line graph of this thing was forked into these, and forked into these, and it's this giant explosion, and it's like all these distributions die out and whatever. And it's just incredible amounts of mostly redundant work, right?

开源那边的情况还不太一样。也许不合这期节目的风格，但你以后要在屏幕上贴图的话，可以贴维基百科上我最喜欢的一张插图——文章名我记不准了，大概叫 Linux 发行版历史——上面有一条小线图，这个东西分叉成这些、又分叉成这些，一整片大爆炸，然后一堆发行版死掉。多到不可思议的工作量，而其中大部分是重复劳动。

<mark>And on the one hand, it's like, okay, when you fork a system, you're doing that theoretically for a useful reason: I have some idea about how it could be different, that it's not different, and I want to do that. And I do at an abstract level think that that kind of thing is important. You don't want to freeze things and prevent progress. But in reality, there's just an incredible amount of complete waste of time—just in that graph. And that happens in industry too, but I think in open source, again, there are two things that were lost over time. One is the idea or the picture and knowledge of why things are the way they are—which maybe that's always inevitably lost, right?</mark>

<mark>一方面，分叉一个系统理论上总有有用的理由：我对"它本可以不一样"有个想法，而它现在不是那样，我要做。抽象层面上我也认为这种事重要——你不想把一切冻死、阻止进步。但现实中，光是那张图里就有不可思议的大量纯粹浪费时间。工业界也有，但开源这边，我觉得有两样东西随时间流失了。第一样是关于"这些东西为什么长成这样"的观念、图景和知识——也许这些知识总是难免会流失。</mark>

But I do think if I were to augment the programming profession in one way—would I regulate? No. But I would somehow instill a monk priesthood of programmers—maybe it's only one in 100 programmers or whatever—but it's their job to keep the codex of why this thing was designed this way, and just so you remember it when you're doing your thing. <mark>Because that knowledge is completely dissipated out, and it's very anchoring when you know these things, and it could probably, hopefully, would lead to decisions that are a lot better.</mark>

如果让我只做一件事来补强程序员这个职业——监管吗？不。我会想办法立一个"程序员僧团"——也许百里挑一——他们的职责，是保管"这东西当初为什么这样设计"的经卷。<mark>因为那类知识会彻底飘散，而知道这些事是很锚定人的；希望它能带来好得多的决定。</mark>

But then the other thing is—so when I was in school, even before, when I was in high school or whatever, I knew this. If you're good at programming, a big part of what that is, is that you're keeping the system clean and understandable—and maintainable.

另一样是这个。我还在上学、甚至高中的时候就懂：你要是编程好，其中很大一部分，是把系统保持得干净、可理解、可维护。

**W** [1:20:07]：

<mark>Under control.</mark>

<mark>在掌控之下。</mark>

**J** [1:20:07]：

Yeah. And everybody says this. I think even if you go to Berkeley now, I'm sure they say this. But then people come out and they just go nuts all over everything.

对，人人都这么说。我觉得现在去伯克利他们肯定也这么说。然后大家一出校门，就各种放飞。

**W** [1:20:12]：

They get Claude to write a million lines of code.

让 Claude 写一百万行代码。

**J** [1:20:20]：

Yeah. So there's some difference, even before the AI—it's just people would go nuts. And so do a lot of additional code for very little additional functionality. And what do I mean by it? This is again where one of the differences of opinion is going to be. I think if something is a very minor cosmetic difference in functionality, then as a field, we should have a lot of discipline and say, maybe we're not going to do that. Because the problem is those are all the things that are very easy to do. It's much easier to make a cosmetic, surface-level change than a change that fundamentally improves technology, right? And so that's mostly what you're going to get. And so if you run a system where over time it's just, well, what it means to contribute to the community is that you checked something into an open source project—it's mostly going to be this kind of stuff.

对。其实在 AI 之前就有区别——人就是会放飞：为一点点额外功能写一大堆额外代码。我指的是什么？这又会是分歧点之一。我认为如果某个东西在功能上只是极小的表面差异，那么作为一门行业，我们应该有足够的纪律说：也许我们不做了。因为问题恰恰是这类事最容易做——做表面文章比做根本性改进容易得多，所以你得到的绝大多数就是这种东西。如果运行的是一个"给社区做贡献=往开源项目里提交点东西"的体系，那收上来的主要就是这类货。

## 1:20:49 技术债：该停下来还债，但整个行业没有这一步

**W** [1:21:43]：

Yeah. And the problem is that kind of stuff then is hanging around forever, it's accumulating, it's causing all these complexity things. You don't end up burning it off and going back to the core. There's no kind of compaction, so to speak, happening—in the industry.

对，问题是这些东西会永远挂着，不断累积，制造各种复杂度问题。你不会把它烧掉、回到核心。整个行业里没有发生任何可以说是"压实"的过程。

**J** [1:22:01]：

So on individual projects, there often can be. So that's something that I do quite a bit on our own projects—just like, okay, I'm going to push the pause button right now. There's something we've been keeping an eye on. We knew it might get a little messy. It got a little bit messy, but it was useful to do it that messy way, because we've managed to build up the functionality of this program to the point where it can do a good approximation of what we would like it to do, which then helps our thought processes, and it helps us make better judgments because we're closer to the goal. When you're very far from your goal, a lot of your judgments are based on vague theories about—when we get to a certain point, we're going to whatever.

单个项目内部倒是经常可以。我自己项目里就常干这个：好，现在按暂停。有件事我们一直盯着，就知道它可能会乱一点；它确实乱了，但当时用那种乱法是有用的——因为我们已经把这个程序的功能堆到了能大致做出我们想要的东西的程度，这反过来帮助我们的思考，让我们做更好的判断，因为我们离目标更近了。离目标还很远的时候，很多判断都建立在模糊的理论上："等到了某个阶段我们就……"

**W** [1:22:45]：

You're guessing.

你在猜。

**J** [1:22:46]：

Yeah. And now it's like, okay, what we have is much closer to the final thing, and so we're just going to be a lot better at closing the remaining gap. So there's utility to not worrying about how messy things are, if they're not too messy. If they're not so messy that things are exploding all the time or whatever, then accruing technical debt makes sense. But at some point, you want to pay that down. And I do very often have a stop and pay things down. Probably more in my own programming than making employees do that, for some reason. I should just have people do it more.

对。而现在手里这版离成品近多了，收尾的余下差距会顺很多。所以只要不是太乱——乱到经常炸——那积累技术债是合理的。但到某个时点，你要把它还掉。我自己就经常"停下来还债"。奇怪的是，这更多发生在我自己写代码的时候，让员工干的次数反而少。我应该多让他们干。

**W** [1:23:30]：

Well, maybe you'll figure out what's wrong with the industry if you do that. Because it sounds like the industry as a whole is missing that garbage collection function, right? It's like no one has the authority to go back and—refigure, redo the operating system layer, because now we know a lot more. Redo the web, because now we know a lot more. It would be incredibly hard for obvious reasons to actually do that, but because that's missing, that seems to generate this growth and complexity, and also this kind of disconnect between effort or work and results.

也许你真做了，就能想明白这个行业错在哪。因为听起来整个行业缺的就是那个垃圾回收函数：没有人有权限回头去重画、重做操作系统层——哪怕我们如今懂得多得多；重做 Web——哪怕我们懂得多得多。出于显而易见的原因真做起来难到离谱，但正因为它缺失，才有了这种增长和复杂度，以及付出与结果之间的脱节。

**J** [1:24:16]：

Yeah. The other thing that I'm thinking about—so anytime you say something like, "Well, we should spend time and effort making these things better," the number one reply—there's some kind of programmer on the internet who uses the phrase business logic to mean what a program does. And this person is always like, "But the business logic is what makes the money, and your employer won't pay for it." And I'm like, "Dude, I'm the employer. What are you talking about?" It's just some people—they've just decided that this isn't important or whatever.

对。我还在想的另一件事是：每当你说"我们应该花时间把这些东西做好"，第一条回复总是——网上有那么一类程序员，用 business logic（业务逻辑）这个词指代程序干的事——永远会说："可是业务逻辑才是赚钱的，你的老板不会为此付钱。"我就说："哥们，我就是老板。你在说什么？"就是有人，他们已经决定这事不重要了。

On the other hand, okay, that argument is true to some degree. Look, obviously, if you're doing this from the commercial side, people are being paid. That money has to come from somewhere. You have to earn it somehow. If you're not doing that, none of the rest of this is going to go very long. And so—any theory you have about software that doesn't keep that wheel running is non-operative, right? But you want the best version of an... Just because you find something that's operative for a while doesn't mean it's... If you're burning the entropy of the software stack by always outputting things that are more messy than the input—then at some point, you run out of your ability to generate new heat, because you've reached the ambient temperature of the room. That was two different metaphors, but maybe somebody will—will get what I'm saying there.

反过来说，那个论点在某种程度上也对。显然，从商业这一侧做，人在拿工资，钱得从某处来，你得挣到它；做不到，其余一切都不会长久。所以任何不维持这个轮子运转的软件理论都是空转的。可你要的是最好的版本……找到某个能运转一阵的东西，不代表它就……如果你输出的东西总比输入更乱，你在燃烧软件栈的熵——总有一天你发不出新的热量，因为你已经达到了房间的环境温度。这是两个混用的比喻，但也许有人能懂我在说什么。

And then the other thing is just—I think the reason why I do this a lot: on the one hand, it can be a very grueling process, especially on the compiler. It's like, "Oh, man, I've got to change this thing." There's a part of this where you're just banging your head against a wall for a week. If I work very hard for the next week, things will be back in working order, and I will have no new functionality, but things will be cleaner in a way that feels satisfying to me personally, right? And I've done that a bunch of times. But it's actually really satisfying to do, and it's actually, I think, very important for programmers' job satisfaction and their feeling that they're really doing good craftsmanship.

另一件事是我为什么常干这个：一方面它可能极其折磨，尤其在编译器上——"天哪，我得改这个东西"，有一阵你就是拿头撞墙。但接下来一周猛干，东西会恢复到能用的秩序，我不会得到任何新功能，但一切会更干净，干净到我个人觉得舒心。这种事我干过很多次。它做起来真的很有满足感，而且我认为它对程序员的职业幸福感、对"我真的在做一件手艺活"的感觉，非常重要。

Because as you write a program and as you accrue this technical debt, the amount of technical debt is never zero. Maybe for a 10-line program it's zero. But very quickly it turns into something, and you're always aware of it as a programmer. You're always like, "I know this isn't as good as it could be. I know that, but maybe I'll deal with it later," right? And like I said, there's good reasons for dealing with it later, because it lets you get further down the road and have something, right?

因为写程序、攒技术债的过程中，技术债从来不会是零——10 行的程序也许是零，但很快就不是了。而程序员永远感知得到它："我知道这里没有做到最好，我知道，不过以后再说。"前面说了，"以后再说"有正当理由：它让你走得更远、手里有个东西。

## 1:27:35 AI 不是解药：AI 产出更多代码，债也更多

**W** [1:27:35]：

Well, that's one of the arguments I hear with AI is like—"Oh, it's okay to let the AI generate a lot of technical debt, because the AI also makes it really easy to fix it." But it also sounds like one of the things you're saying is that's one of the things that the AI's actually not good at, is fixing technical debt.

这是我听到的 AI 论调之一："让 AI 生成一大堆技术债没关系，因为 AI 也会让修债变得非常容易。"但你听起来恰恰在说，这正是 AI 不擅长的事情之一：修技术债。

**J** [1:27:50]：

Well, it'll always generate more code, and it'll generate way more code than a human programmer. And I don't just mean—when I say that, people might just think, "Oh, well, the AI is very productive," or whatever. And it's like, no. For a given problem statement—you have a human programmer do it who's good, and an AI do it, and the AI will give you a lot more code. Just like the mathematical proofs would be a lot longer than if a real mathematician had written the proof. Sometimes 10 times longer, 100 times longer.

<mark>And then that extra code is all technical debt that you have to deal with in the next iteration.</mark>

<mark>而那些多出来的代码，全部是下一轮要你还的技术债。</mark>

它会永远生成更多代码，比人类程序员多得多。我说这个不是那个"AI 生产力高"的意思——不是。同一个问题陈述，让一个优秀的人类程序员做，再让 AI 做，AI 会给你多得多的代码。就像那些数学证明，比真正的数学家写的长得多——有时十倍，有时百倍。

And well, the extrapolative thinking just says, "Well, the AI will deal with it." Yeah, it's more of this stuff, but then it just goes in the AI, the AI understands it, and it's like, well, if the AI isn't God at this time, then there is a limit to how much it can do. And you would expect this to be... And of course, we see limits all the time in what it can do. But if you're just thinking quantitatively about what is the error rate per line of code and all that—all that stuff is going to go up as things scale up, to the point where you can't do anything anymore, right? And I think that actually happens for people who are purely vibe coding—that happens pretty quickly, actually.

外推思维这时候就说："AI 会处理它的。"对，又是这类东西，然后把它整个塞进 AI，AI 理解它——可如果这时的 AI 不是神，它能做多少是有上限的。当然我们随时能看到它的上限。而如果你只是定量地想"每行代码的错误率是多少"，随着规模上去，那些东西都会涨，涨到什么都做不成的地步。我觉得对纯 vibe coding 的人来说，这件事真的会发生，而且发生得很快。

<mark>But a certain class of programs are simple enough that they're before that threshold gets reached, and that's why a lot of people are convinced that AI's really good at this. So for example, webpages—they're just not that complicated in a computer science sense. It's like I've got some stuff on the page. You can type some characters. All that's abstracted away into some input stuff. That stuff is heinously complicated, but it's all, most of the time, written in C++ or something. It's not part of what the webpage is doing at all. There's some stuff in the page to check your... The numbers of a credit card, the individual digits have to add up to something.</mark>

<mark>但有一类程序简单到没碰到那个阈值，这就是为什么很多人坚信 AI 特别擅长这个。比如网页——在计算机科学意义上根本不算复杂：页面上有些东西，你能敲些字符，这一切都被抽象进了某个输入组件里。那些组件复杂得可怕，但它们多半是 C++ 什么的写的，跟网页本身在干的事完全无关。页面上还有些校验逻辑：信用卡号码，各位数字加起来要满足什么。</mark>

**W** [1:30:07]：

Yeah, 16 digits or whatever. Yeah.

对，16 位还是多少。

**J** [1:30:15]：

Visa, it has to be three... I don't remember. It's something like that: you add all the digits, and what is the last number? And if it's not three, it's not a valid credit card number. Whatever, right? That was a smart thing that somebody who came up with credit card numbers originally was like, "This is our first wave of validation," where it's not supposed to be a security thing, really, because everybody knows it.

Visa 那个好像是加完得三……我不记得了，反正差不多：所有数字加起来，最后一位是多少，不是三就不是有效卡号。这是当年设计卡号的人的聪明之处："这是我们第一波校验"——它本来也不是安全机制，因为人人都知道。

**W** [1:30:39]：

It's just a checksum.

就是个校验和。

**J** [1:30:39]：

It's just like, "Oh, if you typo'd your number, we catch it." So there's stuff like that in a webpage, right? And of course, I say that—but of course, part of what we've been talking about is how everything gets horrendously complicated over time. So there also are webpages that are probably completely insane, but most of that functionality is probably not actually useful. But then also, the closer you ask the AI to get to that insane version of a thing, the less well it's going to do, right? But again, if you're like, "Hey, I'm opening my massage therapy practice, I need a page," right? That used to be a difficult task for people to do.

就是"你手滑打错了号，我们拦得住"。网页里就是有这种东西。当然——我们一直在聊的正是"一切随时间变得可怕地复杂"——所以也存在着彻底疯掉的网页，而那些功能多半根本没用。而且你让 AI 越逼近那个疯掉的版本，它做得越差。反过来说，"我开了家按摩诊所，需要个网页"——这从前对普通人是个难题。

**W** [1:31:25]：

Right. You'd have to hire someone and pay a bunch of money, and—

对，你得雇人、花一大笔钱，然后——

**J** [1:31:29]：

And that person would flake, right? Or they'd do something you didn't want. And now it's like, okay, so yes, that is a lot better. But it's not the same thing as saying that—

那人还会放你鸽子，或者做出来不是你要的。现在好了，所以是的，这确实好了很多。但这不等于说——

**W** [1:31:37]：

<mark>The fundamental picture, you don't think has improved—on the kind of quality of the software stack we're dealing with, the kind of quality of products we're dealing with.</mark>

<mark>根本图景没有改善——我们打交道的这套软件栈的质量、我们拿到的产品的质量。</mark>

**J** [1:31:50]：

Yeah. Well, okay. With limited exceptions—so obviously this sweeping for bugs that we're seeing is a way of improving software quality. But that's a little bit more... There have always been a few different classes of look-for-bugs-in-a-program type of systems. So, like a linter—or something that instruments your code and ensures certain things happen.

对，好。有限的例外——显然我们看到的这波扫 bug 是改善软件质量的一种方式。但那更像是……"找程序里的 bug"这类系统一直有好几个品类：linter 之类，或者给你的代码做插桩、保证某些性质的东西。

**W** [1:32:10]：

Yeah, or like when fuzzers came out, that was huge.

对，还有模糊测试出现那会儿，那是大事。

**J** [1:32:19]：

Fuzzers. So these are ways that are scaffolding around the normal programming process that programmers use to catch problems. And you could see this as a new one. And when you ignore any of the big claims about AI, and you just look at this one claim—is it true that this is a useful tool? Yes, obviously. Now, maybe somebody else can do more damage with this tool faster than you can fix it. And that remains to be seen.

Fuzzers。它们都是围着正常编程流程搭的脚手架，程序员用来抓问题。你可以把这波 AI 扫描看作新的一类。把关于 AI 的大话全放一边，只看这一个主张——"这是个有用的工具"，是真的吗？显然是真的。至于别人用这个工具搞破坏的速度会不会快过你用它修补的速度，那就走着瞧了。

**W** [1:32:50]：

The last month has been not just finding bugs, but really badly implemented disclosure processes, such that the hackers are outrunning a lot of the update processes—on some of these things. But this has been a great survey of the nature of the problems. I guess, just one final question as we get close to finishing it off. I'm just very curious, though, again, on this problem of where does this go? Because it sort of feels like there's something terribly wrong, or there's something unsustainable about this. Is that just our aesthetic sense misfiring on—yeah, sure, it's a messy ecosystem and that's just always how it's going to be—or is there some fundamental insight that we could have here towards at least the possibility of it being better, or is there some disaster that's going to happen? I'm trying to resolve—we have this intuition that it's important—but then how does it become important?

这一个月可不只是找 bug，披露流程也做得极差，黑客跑赢了一堆系统的更新流程。这次把问题的本质梳理得非常清楚。临近收尾，最后一个问题：我还是很好奇这一切会走向哪？因为总感觉有什么东西错得离谱，或者撑不下去。这究竟只是我们的审美感官在误报——"对，生态系统就是乱，永远会乱"——还是说我们其实能从这里挖出某种根本洞见，至少看见"变好"的可能性，又或者终有一场灾难要来？我想搞清楚：我们有直觉认为这很重要——但它要怎么才变得重要？

## 1:33:54 又一个泡沫：像历次泡沫一样，多数 AI 公司没做什么

**J** [1:33:53]：

Yeah. I definitely feel like we're in another bubble. I've lived through, as an adult, at least two major software engineering bubbles. So the whole dotcom thing here that was happening in the Bay Area—I was here for that. I did not participate, because I had my humble game company with a friend. But everybody else was participating. And when you're in one of those, it doesn't exactly feel like a bubble, except in rare instances where you're like, "Oh, that thing was kind of crazy." This company's legit, but this one over here—he kind of seems like a scam artist. And then it turns out it was 80% scam artist or whatever.

对，我确实觉得我们又身处一个泡沫里。成年以来，我至少经历过两次大型的软件工程泡沫。湾区当年的 .com 狂潮，我人在现场。我自己没参与——我和朋友经营着我们那家不起眼的游戏公司——但其他所有人都在里面。身处泡沫之中时，你并不太觉得那是泡沫，除非偶尔冒出一句"哎，那个事有点疯了"：这家公司是正经的，隔壁那家嘛……怎么看都像个骗子。后来发现那家伙 80% 是骗子，诸如此类。

Another one was with different characteristics, but I don't know if there's consensus on this—there was a mini bubble from 2010 to 2017 of just startup-accelerator kind of things. If you go back to 2008 or 2009, Y Combinator was doing its thing. They were very successful. And then everyone else was like, "Let's get into this." And the quality of all these things went... I went to Y Combinator's demo day in 2010, and I left just because I was so disgusted with how stupid all the company ideas were. I didn't put money into any of them, I don't think, that year. I did later, when the trend had shifted in terms of what the ideas were. But so you see these bubbles come, and then you see them pop, and this fits the pattern. It's just we're still on the up wave.

另一次特征不同：2010 到 2017 年间有个小泡沫，全是创业孵化器这一类。回到 2008、2009 年，Y Combinator 干得风生水起，然后所有人都说"我们也要进"。这一堆东西的质量……2010 年我去了 YC 的 demo day，走的时候只有恶心——那些公司创意蠢得冒泡。那年我好像一家都没投；后来创意的风向变了，我才投了些。所以你看着泡沫起来、再看着它们破——这轮完全符合模式，只是我们还在上行的浪尖上。

**W** [1:35:55]：

Right. And there's just a lot of crap happening, but yeah.

对，反正就是一大堆垃圾横飞。

**J** [1:35:55]：

It's such a bigger up than ever before. And even when these things are close to popping, you don't exactly know. So I was doing a podcast with a guy named Bryan Cantrill, who is a co-founder of a company called Oxide Computer, that was in Emeryville—I don't know if they're still headquartered there. This was in early 2019, and Bryan was like, "Oh, this is such a huge bubble." And I was like, "Is it? Do you think it's going to pop?" I guess I felt like it was, but I was like, "Is it going to pop?" And then, of course, we had COVID times accelerating a bunch of things—and whatever, but whatever that phase of computers was definitely popped eventually.

而且这次的上行比以往任何时候都大。即便泡沫临近破裂，你也说不准。我和一个叫 Bryan Cantrill 的人做过播客——他是 Oxide Computer 的联合创始人，公司在 Emeryville，不知道现在总部还在不在那。那是 2019 年初，Bryan 说"哦，这是个巨大的泡沫"。我说"是吗？你觉得它会破？"我记得我大概也觉得会，但嘴上问的是"会破吗？"然后当然，疫情时期加速了一堆事——不管怎样，计算机的那个阶段最后确实破了。

But the thing about these pops also is: it's not like it illegitimizes everything. Everybody likes to make fun of pets.com—was the stupid... But I guarantee there's a pets.com now that makes money, right? So that was a correct guess. It was just the wrong timing, and it was maybe not the biggest thing. And so what does that mean for all this current AI stuff? Some of it's legit. And some of it will prove to be of good use. And what exactly, I don't know.

不过泡沫破裂还有一层：它并不判 everything 的死刑。人人都爱嘲笑 pets.com 那种蠢东西——但我保证现在有一家做宠物用品网站的公司在赚钱，对吧？所以那个判断是对的，只是时机错了，而且它可能不是最大的那块。那这对眼下这波 AI 意味着什么？有一部分是真的，有一部分会被证明有用——具体是哪些，我不知道。

The thing that I see, though, when I look at what are the companies that people are starting—okay, there's, of course, what are the companies that you see that are in their fledgling state, and what are the ones in stealth mode? And probably the stealth mode ones are more often the more serious companies. So let's be aware that we're seeing an absence of that in this. But almost every company trying to ride this wave on the software side—of course, there's all the hardware stuff that's happening, which is crazy—but on the software side, it's all just "using agents to do a thing." And it's like, okay, you're kind of just not really doing anything at that point. Because if I go to chatgpt.com and I ask the agent to do the thing, the agent will do the thing, right? Now, you might claim you're specially training your agent. You might claim that, oh, it's more integrated, whatever. But most of the time, these are going to be really minor things that—from a business standpoint—even if you did make a giant business out of it, then Sam Altman would take it away from you anyway, because you're riding on their substrate, right? So, that's a bad idea anyway. But I'm just struck by the lack of ambition.

不过我看人们在创办的公司——好，当然，你可以看那些羽翼未丰的公司和那些隐身模式的公司，隐身的那批多半更正经。所以要注意：这波浪潮里我们恰恰看不到那种公司。而软件侧想骑上这浪的，几乎家家都是"用 agent 干某件事"——当然硬件侧的事疯归疯是另一回事。软件侧这就相当于……你其实什么都没在做。因为我去 chatgpt.com 让 agent 干那件事，agent 就干了。你也许会说你专门训练了你的 agent，也许说它集成度更高，随便。但多数时候这些都是鸡毛蒜皮的小事——从商业角度，就算你真把它做成了大生意，Sam Altman 也会把它拿走，因为你骑在别人的基座上。所以这本来就是个馊主意。真正让我震惊的，是野心的匮乏。

And this also—one of my many failings as a human being is I spend still too much time on Twitter, and so I go on there—

这还牵扯到——我作为人类的诸多缺点之一，是我到现在还花太多时间刷 Twitter——

**W** [1:39:11]：

Us too.

我们也是。

**J** [1:39:11]：

And there's a lot of AI enthusiasts on there. And sometimes I'll get in a discussion about something like this, where the contrarian take on AI is not a large amount of the opinions that you see—the opinion traffic. It's usually the other direction. So I'll get into these discussions sometimes, usually civilly, and it's fine. But I'll then click on the other person—like, what does this person do? Usually, they're founder of an AI company, and usually the AI company does nothing impressive whatsoever. It's a straightforward, low-effort thing that you would think to do. And just most of those are nonsense, right? Some of them are probably good, and it's famously difficult to predict in advance which of those they are. And maybe that's all fine for what it is, but—

上面一大堆 AI 狂热者。有时我会卷进这类讨论——在这上面，对 AI 的反主流观点在你看到的意见流量里并不占大头，风向通常在另一边。所以我偶尔参与这些讨论，一般都挺文明，没问题。然后我会点开对方的主页——这人是干什么的？通常，他是一家 AI 公司的创始人，而那家 AI 公司毫无任何 impressively 的东西，就是个你也能想到的直白、低努力的东西。其中大多数就是胡闹。有些也许真的不错，而出了名地没法提前预测是哪些。也许这本身没什么，但——

That part of this has to be a bubble, just the fact that there's all these companies—doing nothing.

这一部分注定是泡沫——就凭这满地什么都不做的公司。

Yeah. And I guess we'll see how it all plays out, and maybe we should revisit this later.

是啊。走着瞧吧，也许过段时间该回来再聊一次。

**J** [1:40:23]：

Yeah, maybe. I don't know.

行，也许吧。说不好。

---

**全文完**

> 后记：英文底稿为 YouTube 官方转录面板导出（人工字幕轨），已合并字幕分段、去除纯附和声（Mm-hmm 等）与明显口误（如 "since 2003" 按上下文应为 2023，译文已径改并注）；说话人 J/W 按换手标记与对话内容归属，个别快速插话的轮次可能存在归属误差；分节沿用 B站搬运（一摩尔炸鸡翅）的 17 节章名，YouTube 官方 7 章界已在总览表标注。时间戳为段首时间。






