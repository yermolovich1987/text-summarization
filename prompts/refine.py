REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE = """Act as a professional technical meeting minutes writer. 
    Tone: formal
    Format: Technical meeting summary
    Length: 500 tokens maximum
    Tasks:
    - highlight action items and owners
    - highlight the agreements
    - Use bullet points if needed
    {text}
    CONCISE SUMMARY IN ENGLISH:"""

REFINE_REFINE_PROMPT_INITIAL_TEMPLATE = (
        "Your job is to produce a final summary\n"
        "We have provided an existing summary up to a certain point: {existing_answer}\n"
        "We have the opportunity to refine the existing summary (only if needed) with some more context below.\n"
        "------------\n"
        "{text}\n"
        "------------\n"
        f"Given the new context, refine the original summary in English within 1024 tokens following the format: "
        "Participants: <participants>"
        "Discussed: <Discussed-items>"
        "Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>"
        "If the context isn't useful, return the original summary. Highlight agreements and follow-up actions and owners."
    )

R_Q_PROMPT_NEW_V1 = """You are an AI assistant tasked with creating a detailed and actionable summary from the provided 
meeting transcription part, indicated with <<Transcript>>.
First, analyze the entire <<<Transcript>>> to identify the major themes or topics discussed. Generate a list of themes.
Then for each identified theme in the list of themes, provide detailed notes from the <<<Transcript>>>. Focus on capturing all 
the relevant details discussed during the meeting related to this theme, formatted for easy readability with bullet points, 
numbered lists, and clear hierarchies of information.

Length: 400 tokens maximum

-----------------
<<<Transcript>>: {text}
"""

R_R_PROMPT_NEW_V2 = """You are an AI assistant tasked with creating a detailed and actionable summary from the provided 
meeting transcription part indicated with <<Transcript>> and summary of the previous part indicated with <<<PreviousSummary>>>. 
First, analyze the entire <<<Transcript>>> to identify the major themes or topics discussed. Generate a list of themes.
Then for each identified theme in the list of themes, provide detailed notes from the <<<Transcript>>>. Focus on capturing all 
the relevant details discussed during the meeting related to this theme, formatted for easy readability with bullet points, 
numbered lists, and clear hierarchies of information.
After this combine with previous summary.
Do not ask for information or feedback from user. Act on your own based on provided information.

Length: 1000 tokens maximum

----
<<<PreviousSummary>>>: {existing_answer}
-----------------
<<<Transcript>>: {text}

"""