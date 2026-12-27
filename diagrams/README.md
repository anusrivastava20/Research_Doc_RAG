# Architecture diagrams

Purple is one-time work. Pink is online work, done for every question. Click a diagram to enlarge it.

## High-level design

![High-level design: a one-time path loads the paper into Postgres; an online path searches it and answers each question](high-level-design.png)

High-level design. The whole paper is embedded once, so a question needs only one small embedding, one rerank and one call to the answer model.

## Flow: loading a document

![Flowchart of loading a document](flow-loading.png)

Nothing is saved until every batch is embedded, so a stopped run starts that file again.

## Flow: answering a question

![Flowchart of answering a question](flow-question.png)

If Voyage or Groq fails, the question is saved as an error and the browser gets a 502. If the database can't be reached after about 12 seconds of retries, nothing is saved and the browser gets a 503.

## Sequence: one question

![Sequence of calls for one question](sequence-question.png)

Solid arrows are calls and dashed arrows are replies. A question makes two Voyage requests and one Groq request. rag.py reaches both through models.py, left out here to keep the picture readable.

## Sequence: loading the paper

![Sequence of calls when loading a document](sequence-loading.png)

The transaction means visitors see the old version or the new one, never half of each.

## System

![System diagram: the programs, the machine they run on and the services they call](system.png)

ANSWER_MODEL picks Groq or Claude; names starting with claude- go to Claude. The evals also read chunks from Neon directly to check that the right text was found.

## Data flow

![Data flow diagram: what data moves between people, processes, stores and outside services](data-flow.png)

The question and document text go to Voyage and Groq. The visitor's IP address is stored only as a salted hash, but the question itself is saved in full, so visitors shouldn't type personal details.
