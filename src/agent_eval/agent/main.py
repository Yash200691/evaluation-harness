from shopping_agent import create_shopping_agent
userInput=input("Enter your message: ")

shopping_agent=create_shopping_agent()
state={"messages":[userInput]}

response=shopping_agent.invoke(state)
print(response)
