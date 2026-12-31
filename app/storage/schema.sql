-- {dimension} is filled in by app/storage/database.py from the embedding model.
CREATE TABLE IF NOT EXISTS index_settings (
    only_row        boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    embedding_model text NOT NULL,
    dimension       integer NOT NULL,
    chunk_tokens    integer NOT NULL,
    chunk_overlap   integer NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    filename       text NOT NULL,
    title          text NOT NULL,
    file_type      text NOT NULL,
    size_bytes     bigint NOT NULL,
    page_count     integer,
    content_hash   text NOT NULL UNIQUE,
    department     text,
    status         text NOT NULL CHECK (status IN ('active', 'superseded')),
    effective_date date,
    extra          jsonb NOT NULL DEFAULT '{}',
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal     integer NOT NULL,
    content     text NOT NULL,
    heading     text NOT NULL,
    page_start  integer,
    page_end    integer,
    token_count integer NOT NULL,
    -- Number of indexed words, which BM25 uses to normalise for length.
    word_count  integer NOT NULL,
    embedding   vector({dimension}) NOT NULL,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- An inverted index: which chunks contain a word, and how often. PostgreSQL's own ts_rank
-- ignores how rare a word is, so BM25 is computed from this table instead.
CREATE TABLE IF NOT EXISTS postings (
    word      text NOT NULL,
    chunk_id  bigint NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    frequency integer NOT NULL,
    PRIMARY KEY (word, chunk_id)
);
CREATE INDEX IF NOT EXISTS postings_chunk_idx ON postings (chunk_id);

CREATE TABLE IF NOT EXISTS conversations (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role            text NOT NULL CHECK (role IN ('user', 'assistant')),
    content         text NOT NULL,
    citations       jsonb NOT NULL DEFAULT '[]',
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages (conversation_id, id);
