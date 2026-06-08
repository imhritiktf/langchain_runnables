from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnableLambda
)
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class Joke(BaseModel):
    joke: str = Field(description="give a joke about the topic")


parser2 = PydanticOutputParser(pydantic_object=Joke)

model = ChatOllama(model="qwen2.5:3b")

prompt = PromptTemplate(
    template="""
Generate a joke about {topic}.

Return ONLY valid JSON.

{format_instruction}
""",
    input_variables=["topic"],
    partial_variables={
        "format_instruction": parser2.get_format_instructions()
    }
)

joke_gen_chain = RunnableSequence(
    prompt,
    model,
    parser2
)

parallel_chain = RunnableParallel({
    "joke": RunnableLambda(lambda x: x.joke),
    "word_count": RunnableLambda(lambda x: len(x.joke.split()))
})

final_chain = RunnableSequence(
    joke_gen_chain,
    parallel_chain
)

result = final_chain.invoke({"topic": "AI"})
print(result)