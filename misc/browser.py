from browser_use import Agent, BrowserProfile, BrowserSession, ChatAnthropic
from dotenv import load_dotenv
import asyncio
import os

# Load environment variables
load_dotenv()

# Configure browser profile
browser_profile = BrowserProfile(
    headless=False,
    disable_security=True,
    wait_for_network_idle_page_load_time=3.0,
    viewport={"width": 1280, "height": 1100},
    locale="en-US",
    highlight_elements=True,
    viewport_expansion=500,
)

# Initialize browser session
browser_session = BrowserSession(
    browser_profile=browser_profile,
)

# Use browser-use's own ChatAnthropic (NOT langchain_anthropic)
llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
)

# Define the task
task = "Find the cheapest nonstop flight from Dubai to COK (Cochin) in economy class for tomorrow for one passenger."

async def main():
    agent = Agent(
        browser_session=browser_session,
        task=task,
        llm=llm,
    )
    result = await agent.run()
    print("Cheapest Flight Details:", result)

asyncio.run(main())