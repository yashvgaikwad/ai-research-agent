from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
#from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

#loads the environment variable file we created in .env that includes API keys so that we have 
# all the credentials
load_dotenv() 

# defining simple python class whuch will specify the content that we want/ response we are expecting
# our llm to generate 
# specify all of the fields you want as output from the llm call
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]
    
# select llm. choose what model you wanna pick    
llm = ChatOpenAI(model="gpt-4o-mini")
#llm2 = ChatAnthropic(model="claude-3-5-sonnet-20241022")

# this allows us to take the output of the llm (llm = ChatOpenAI(model="gpt-4o-mini"))
# and parse it into our model (class ResearchResponse(BaseModel): ........)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [   # can find all of this information below in langchain documentation online
        (
            "system", #information to llm so it knows what its supposed to be doing 
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"), #this is coming from the user
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())
# what partial means is we are gonna partially fill in the prompt by passing the format instructions.
# it uses our parser that we created, takes our pydantic model & turns it into a string that we can then
# give it to the prompt


# tools are the things that llm/agent can use that we can either write ourselves or get from LC community
tools = [search_tool, wiki_tool, save_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True) 
# verbose = True means we can see the thought process of the agent

query = input("What can i help you research? ")
raw_response = agent_executor.invoke({"query": query})

# its possible the model can mess up and give error
try:
    structured_response = parser.parse(raw_response.get("output")[0]["text"])
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)