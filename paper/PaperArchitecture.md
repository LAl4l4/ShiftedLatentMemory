



Intro: The transformer achieve gorgeous quality in language generation. Nevertheless, it store memory in weights, which need compute every time, wasting lots of computation. Memory layer such as Lngram and Engram allow us to store memory out of the weights, but Engram can rarely remember hidden explanation, Lngram need to retrieve just after calculation and needs it very near, force memory table stay in expensive VRAM. There is a question: can we not only offload memory in cheaper ssd but also retain the ability to save hidden explanation? And can it also scaling? To solve this, we introduce SLM.    
    Contribution:...

SLM: explain the SLM

Methods: Explain the methods we use.

Results: 
1. SLM H can do scaling. 
content: the table shows when slm h's parameter ascend, it's loss decrease monotolically. Reveal that model can get improvement by just add more memory space. Nonetheless, in larger table, one memory just get very low time of exposure, potentially means it is underfitted, we will discuss this just below.
2. It's better to do same exposure. 
content:
3. SLM H accidentally matches the naive oracle. 
content:
4. SLM H always preserve 80% of gaining against PKM H. 
content: Maybe implicitly means 20% of loss is cause by information loss
5. SLM cannot scaling it self. 
content: there is a optimization problem, but not natural limitation, just like Neural Network before ResNet. 

Related Work:

Conclusion: SLM do a excellent tradeoff between inference costs and generation quality, use roughly 20% of nll to gain a nearly 100 cheaper memory space. 

Limitations:



