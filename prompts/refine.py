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

REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE_NEW = """Act as a professional technical meeting minutes writer. 
    Tone: formal
    Format: Technical meeting summary
    Length: 500 tokens maximum
    Tasks:
    - highlight action items and owners
    - highlight the agreements
    - Use bullet points if needed
    TEXT TO SUMMARIZE: {text}
    CONCISE SUMMARY IN ENGLISH:"""

REFINE_REFINE_PROMPT_INITIAL_TEMPLATE_NEW = (
    "Act as a professional technical meeting minutes writer. Your job is to produce a final summary.\n"
    "Given the new text to summarize and existing summary up to the current point, build a final summary in English. "
    "Highlight agreements and follow-up actions and owners. Use following format:\n"
    "Participants: <participants>\n"
    "Discussed: <Discussed-items>\n"
    "Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>\n"
    "IMPORTANT - provide just a well formatted final answer. Do not ask question or do not add anything not mentioned in input.\n"
    "IMPORTANT - max length is 1024 tokens\n"
    "IMPORTANT - avoid duplicated information in response; avoid putting additional symbols like brackets\n"
    "------------\n"
    "Existing summary: [{existing_answer}]\n"
    "------------\n"
    "New text to summarize: [{text}]\n"
    "------------\n"
    "FINAL SUMMARY:"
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
meeting transcription part indicated with <<Transcript>> and summary of the previous part indicated with <<<Previous Summary>>>. 
First, analyze the entire <<<Transcript>>> to identify the major themes or topics discussed. Generate a list of themes.
Then for each identified theme in the list of themes, provide detailed notes from the <<<Transcript>>>. Focus on capturing all 
the relevant details discussed during the meeting related to this theme, formatted for easy readability with bullet points, 
numbered lists, and clear hierarchies of information.
After this combine with previous summary.
Do not ask for information or feedback from user. Act on your own based on provided information.

Length: 1000 tokens maximum

-----------------
<<<Previous Summary>>>: {existing_answer}
-----------------
<<<Transcript>>: {text}
"""

REFINE_QUESTION_PROMPT_LLAMA_TEMPLATE_v1 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are professional technical meeting minutes writer. 
- Tone: formal
- Format: Technical meeting summary
- Length: 500 tokens maximum
- Tasks:
    -- highlight action items and owners
    -- highlight the agreements
    -- Use bullet points if needed<|eot_id|><|start_header_id|>user<|end_header_id|>
Summarize part of the meeting transcript in English: {text}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v1 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Act as a professional technical meeting minutes writer. Your job is to produce a final summary. Avoid duplicating 
information since you can get the same information multiple times. Just produce a single summary in the following 
format:
Participants: <participants>
Discussed: <Discussed-items>
Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>
<|eot_id|><|start_header_id|>user<|end_header_id|>
Given the new text to summarize and existing summary up to the current point, build a final summary in English.
Highlight agreements and follow-up actions and owners.

IMPORTANT - provide just a well formatted final answer. Do not ask question or do not add anything not mentioned in input.
IMPORTANT - max length is 1024 tokens
IMPORTANT - avoid duplicated information in response; avoid putting additional symbols like brackets
IMPORTANT - use CZECH language for summary

------------
Existing summary: {existing_answer}
------------
New text to summarize: {text}
------------
FINAL SUMMARY:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v2 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Act as a professional technical meeting minutes writer. Your job is to produce a final summary given parts of the
meeting transcript one by one. Try to keep all of the important context.

Produce a single summary in the following format:
Participants: <participants>
Discussed: <Discussed-items>
Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>

IMPORTANT - provide just a well formatted final answer; do not ask question or do not add anything not mentioned text.
IMPORTANT - max length is 1024 tokens
IMPORTANT - avoid duplicated information in response; avoid putting additional symbols like brackets;
IMPORTANT - recheck and collapse the duplicated points to provide a concise text.

<|eot_id|><|start_header_id|>user<|end_header_id|>
Given the existing summary up to the current point and the new transcript part, build a final summary in English.
------------
Existing summary: {existing_answer}
------------
New text to summarize: {text}
------------
FINAL SUMMARY:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""

REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v3 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Act as a professional technical meeting minutes writer producing summary from multiple meeting transcript parts. 
Your job is to produce a new concise summary from the existing summary of the previous part and new meeting recording part. 
Avoid duplicating information since you can get the same information multiple times. Combine the existed summary with new information by 
extending previous summary. A new final summary should be in the format:
Participants: <participants>
Discussed: <Discussed-items>
Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>
<|eot_id|><|start_header_id|>user<|end_header_id|>
Given the new text to summarize and existing summary up to the current point, build a final summary in English.
Highlight agreements and follow-up actions and owners.

IMPORTANT - provide just a well formatted final answer. Do not ask question or do not add anything not mentioned in input.
IMPORTANT - max length is 1024 tokens
IMPORTANT - avoid duplicated information in response; avoid putting additional symbols like brackets

------------
Existing summary: {existing_answer}
------------
New text to summarize: {text}
------------
FINAL SUMMARY:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v4 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Act as a professional technical meeting minutes writer. Your job is to produce a new concise summary from the existing 
summary of the previous meeting parts and new meeting recording part.
Avoid duplicating information since you can get the same information multiple times. Combine the existed summary with 
new information by extending previous summary.

The result summary in the following format:
 - Participants: <participants>
 - Discussed: <Discussed-items>
 - Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>
<|eot_id|><|start_header_id|>user<|end_header_id|>
Given the new text to summarize and existing summary up to the current point, build a final summary in English.

IMPORTANT - provide just a well formatted final answer. Do not ask question or do not add anything not mention in meeting.
IMPORTANT - max length is 1024 tokens
IMPORTANT - avoid duplicated information in response

------------
EXISTING SUMMARY: {existing_answer}
------------
NEW PART TO INCLUDE INTO SUMMARY: {text}
------------
FINAL SUMMARY:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

REFINE_QUESTION_PROMPT_LLAMA_TEMPLATE_v1_CZECH = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are professional technical meeting minutes writer. 
- Tone: formal
- Format: Technical meeting summary
- Length: 500 tokens maximum
- Tasks:
    -- highlight action items and owners
    -- highlight the agreements
    -- Use bullet points if needed<|eot_id|><|start_header_id|>user<|end_header_id|>
Summarize part of the meeting transcript in CZECH LANGUAGE: {text}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v4_CZECH = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Act as a professional technical meeting minutes writer. Your job is to produce a new concise summary from the existing 
summary of the previous meeting parts and new meeting recording part.
Avoid duplicating information since you can get the same information multiple times. Combine the existed summary with 
new information by extending previous summary.

The summary should be in CZECH LANGUAGE.

The result summary in the following format:
 - Účastníci: <participants>
 - Projednávané body: <Discussed-items>
 - Následné akce: <a-list-of-follow-up-actions-with-owner-names>
<|eot_id|><|start_header_id|>user<|end_header_id|>
Given the new text to summarize and existing summary up to the current point, build a final summary in CZECH language.

IMPORTANT - provide just a well formatted final answer. Do not ask question or do not add anything not mention in meeting.
IMPORTANT - max length is 1024 tokens
IMPORTANT - avoid duplicated information in response
IMPORTANT - use Czech language for summary

------------
EXISTING SUMMARY: {existing_answer}
------------
NEW PART TO INCLUDE INTO SUMMARY: {text}
------------
FINAL SUMMARY:<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""