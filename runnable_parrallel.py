from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel

model = ChatOllama(model="qwen2.5:3b")
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="generate a tweet  about {topic}",
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template="generate a linkedin post on {topic}",
    input_variables=['topic']
)

parrallel_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkedin': RunnableSequence(prompt2, model, parser)
})  

result = parrallel_chain.invoke({'topic':'AI'})

print(result)