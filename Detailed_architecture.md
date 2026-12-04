Traditional neural networks like, 

1. Recurrent Neural Network
2. LSTM (Long Short-Term Memory) network
3. GRU

Parse the sentences -  word by word sequentially, which consumes more memory but no context understanding.

They limits parallelization and slows training on long sequences. **More memory** not equal to **context**

**RNN (Recurrent Neural Network) Limitations**

• Vanishing gradients: Gradients shrink as they backpropagate through time, causing the model to forget earlier inputs over long sequences.  
• Exploding gradients: Repeated multiplication by weight matrices can cause gradients to spike, leading to unstable updates and training crashes.  
• Short effective memory: Best suited for short sequences; quickly loses context as sequence length grows.


**LSTM (Long Short-Term Memory) Limitations**

• Higher computational cost: Multiple gates and a separate cell state mean more parameters, slower training, and higher memory use than vanilla RNNs and GRUs.  
• Sequential bottleneck: Must step through time one token or step at a time, making large-scale parallel training harder.  
• Long-range limits: Much better than plain RNNs, yet still prone to losing track over very long sequences.  
• Overfitting risk: Extra parameters can overfit when training data is small.

**GRU (Gated Recurrent Unit) Limitations**

• Sequential processing: Still relies on step-by-step recurrence, limiting parallel speedups on long sequences.  
• Less expressive capacity: Combining gates and dropping a separate cell state makes it faster and leaner, but sometimes less flexible on complex or nuanced patterns than LSTMs.  
• Persistent gradient & long-context hurdles: Can still face vanishing gradients and struggle with very long-range dependencies or overfitting on small datasets.

To overcome these issues, Google proposed an architecture in 2017, published a paper "Attention is All you need".  
It is the base for transformers used in most of the LLMs today. Transformer parses complete sentences. It uses self attention concept to find the relationship among the words in a sentence.

               The Cat sat on the mat because it was tired

In this sentence "It" refers to "Cat". Transformer mathematically understands that "it" refers to cat with relationship between words using
Key, Values and Queries. 

**Core Building Blocks**

1. Input & output Embeddings: Words or tokens are converted into dense vectors(512D vectors) representing their meaning.  
2. Positional Encoding: Because Transformers process all words at once, they lose track of word order. Positional encodings add mathematical signals to each vector so the model knows where each word sits in the sentence.  
                         Eg. "Man bites dog" vs "Dog bites Man".  
3. Self-Attention (The Core Engine): Each word compares itself to every other word in the sequence to decide what to focus on. For example, in "The animal didn't cross the street because it was too tired," self-attention connects "it" strongly to "animal" rather than "street."  
4. Multi-Head Attention: The model runs multiple self-attention mechanisms in parallel ("heads"), allowing it to track grammar, context, and relationships simultaneously.

<p align="center">
<img src="../images/multi-head%20attention.png" alt="Mult_head_attention.png" width="650" />
</p>p>

6. Feed-Forward Networks: After gathering context through attention, each token passes through standard neural network layers to transform the information. It contains 2028 dimension of neurons, Hidden Layer where more weight calculations happen.  
7. Masked Multi-head attention:  
8. Mult-head Cross attention. 
9. Normalization layer - Stabilizes unstability in connections triggered in multiple neurons by feed forward  network.  
10. Linear. 
11. SoftMax. 

**Encoder - Understand (e.g., BERT):** Reads the whole input bidirectionally to understand context—ideal for classification, search, and sentiment analysis. Output would be conceptual embeddings.  
**Decoder - Generate (e.g., GPT):** Generates text one token at a time while masking future words—ideal for text generation and chat.  
 
Both Encoding & Decoding starts in parallel. In the original paper, 6 encoder and 6 decoder layers are used.   

So, Transformers help to create a powerful network to translate large no. of sentences and pages.  

**Step-by-step flow:** 

Residual connection for not to forget the memory, it avoids vanishing gradient problem.  

**Key Limitations to Keep in Mind** 

• Quadratic memory cost (O(n²)): Comparing every token to every other token means doubling sequence length quadruples memory and compute needs.  
• Data hungry: Because they lack built-in sequential inductive bias, Transformers generally require massive datasets to outperform LSTMs or GRUs on smaller tasks.






