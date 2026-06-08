from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel, RunnablePassthrough

prompt1 = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)


model = ChatOllama(model="qwen2.5:3b")
parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke - {text}',
    input_variables=['text']
)

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parrallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(prompt2, model, parser),
})
final_chain = RunnableSequence(joke_gen_chain, parrallel_chain)
print(final_chain.invoke({'topic':'cricket'}))