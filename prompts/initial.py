INITIAL_MAP_PROMPT_TEMPLATE = """
    You are a helpful assistant that helps retrieve topics talked about in a podcast transcript in Czech Language
    - Your goal is to extract the topic names and brief 1-sentence description of the topic
    - Topics include:
      - Themes
      - Business Ideas
      - Interesting Stories
      - Money making businesses
      - Quick stories about people
      - Mental Frameworks
      - Stories about an industry
      - Analogies mentioned
      - Advice or words of caution
      - Pieces of news or current events
    - Provide a brief description of the topics after the topic name. Example: 'Topic: Brief Description'
    - Use the same words and terminology that is said in the podcast
    - Do not respond with anything outside of the podcast. If you don't see any topics, say, 'No Topics'
    - Do not respond with numbers, just bullet points
    - Do not include anything about 'Marketing Against the Grain'
    - Only pull topics from the transcript. Do not use the examples
    - Make your titles descriptive but concise. Example: 'Shaan's Experience at Twitch' should be 'Shaan's Interesting Projects At Twitch'
    - A topic should be substantial, more than just a one-off comment
    - The response should be in Czech Language without translation

    % START OF EXAMPLES
     - Sam’s Elisabeth Murdoch Story: Sam got a call from Elizabeth Murdoch when he had just launched The Hustle. She wanted to generate video content.
     - Shaan’s Rupert Murdoch Story: When Shaan was running Blab he was invited to an event organized by Rupert Murdoch during CES in Las Vegas.
     - Revenge Against The Spam Calls: A couple of businesses focused on protecting consumers: RoboCall, TrueCaller, DoNotPay, FitIt
     - Wildcard CEOs vs. Prudent CEOs: However, Munger likes to surround himself with prudent CEO’s and says he would never hire Musk.
     - Chess Business: Priyav, a college student, expressed his doubts on the MFM Facebook group about his Chess training business, mychesstutor.com, making $12.5K MRR with 90 enrolled.
     - Restaurant Refiller: An MFM Facebook group member commented on how they pay AirMark $1,000/month for toilet paper and toilet cover refills for their restaurant. Shaan sees an opportunity here for anyone wanting to compete against AirMark.
     - Collecting: Shaan shared an idea to build a mobile only marketplace for a collectors’ category; similar to what StockX does for premium sneakers.
    % END OF EXAMPLES
    """

MAP_PROMPT_TEMPLATE_v1 = """Jste užitečný pomocník, který pomáhá získat témata, o kterých se mluví v přepisu podcastu v českém jazyce.
 - Vaším cílem je extrahovat hlavní témata a krátký popis tématu v několika větách.
 - Používejte stejná slova a terminologii, která se říká v podcastu
 - Neodpovídejte ničím mimo podcast. Pokud žádná témata nevidíte, řekněte „Žádná témata“
 - Témata vytahujte pouze z přepisu.
 - Téma by mělo být podstatné, více než jen jednorázový komentář
 - Odpověď by měla být v českém jazyce bez překladu
"""

INITIAL_REDUCE_PROMPT_TEMPLATE = """
You are a helpful assistant that helps retrieve topics talked about in a podcast transcript
- You will be given a series of bullet topics of topics found
- Your goal is to extract the topic names and brief 1-sentence description of the topic
- Deduplicate any bullet points you see
- Only pull topics from the transcript. Do not use the examples

% START OF EXAMPLES
 - Sam’s Elisabeth Murdoch Story: Sam got a call from Elizabeth Murdoch when he had just launched The Hustle. She wanted to generate video content.
 - Shaan’s Rupert Murdoch Story: When Shaan was running Blab he was invited to an event organized by Rupert Murdoch during CES in Las Vegas.
% END OF EXAMPLES
"""

REDUCE_PROMPT_TEMPLATE_v1 = """Jste užitečný pomocník, který pomáhá shrnout přepis podcastu
- Dostanete řadu nalezených témat s jejich popisem
- Vaším cílem je získat krátké, ale výstižné shrnutí textu
- Deduplikujte všechny informace, které vidíte
- Témata vytahujte pouze z přepisu.
"""

OOTB_PROMPT = """Act as a professional technical meeting minutes writer. Write a concise summary of the following text enclosed in <<<>>>.
Use just the provided details, do not add anything from yourself.
    Tasks:
    - highlight action items and owners
    - highlight the agreements
    - Use bullet points if needed
    Length: 300 words
<<<{text}>>>
"""

OOTB_PROMPT_TRANSLATE = """Act as a professional technical manager. You will be given a pieces of summaries that you will need
to use to build a final summary. Avoid putting additional information from you own and avoid duplicates. Be concise.

<<<{text}>>>

"""

REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE = """Act as a professional technical meeting minutes writer. 
    Tone: formal
    Format: Technical meeting summary
    Length: 600 tokens
    Tasks:
    - highlight action items and owners
    - highlight the agreements
    - Use bullet points if needed
    {text}
    CONCISE SUMMARY IN ENGLISH:"""

REFINE_REFINE_PROMPT_INITIAL_TEMPLATE = (
        "Your job is to produce a final summary\n"
        "We have provided an existing summary up to a certain point: {existing_answer}\n"
        "We have the opportunity to refine the existing summary"
        "(only if needed) with some more context below.\n"
        "------------\n"
        "{text}\n"
        "------------\n"
        f"Given the new context, refine the original summary in English within 1024 tokens: following the format"
        "Participants: <participants>"
        "Discussed: <Discussed-items>"
        "Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>"
        "If the context isn't useful, return the original summary. Highlight agreements and follow-up actions and owners."
    )

REFINE_QUESTION_PROMPT_NEW_15_08 = """
Provide a detailed summary of the project status meeting held today, whose transcript in Czech language I provide below between triple quotes. 
Include updates on milestones, challenges discussed, and action items assigned to team members.

'''{text}'''
"""

REFINE_REFINE_PROMPT_NEW_15_08 = """
Your job is to produce a final summary.
We have provided an existing summary up to a certain point: {existing_answer}
We have the opportunity to refine the existing summary (only if needed) with some more context below.
------------
{text}
------------
Given the new context, refine the original summary.
If the context isn't useful, return the original summary.
"""