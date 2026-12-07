-- Schema for the DR clinical prototype (Supabase / Postgres).
-- Run once in Supabase: Dashboard > SQL Editor > New query > paste > Run.
-- Safe to re-run (IF NOT EXISTS everywhere).

-- 1. One row per fundus image --------------------------------------------------------------
create table if not exists public.fundus_images (
    -- Metadata comes from data/splits/idrid/idrid_metadata_synthetic_v1.csv (frozen, checksummed).
    image_id             text primary key,        -- IDRID-I-0001 ... IDRID-I-0516
    patient_id           text not null,           -- IDRID-P-xxxx, SYNTHETIC (one per image)
    dataset              text not null default 'IDRiD',
    source_folder        text not null,           -- IDRiD folder ("a. Training Set" / "b. Testing Set");
                                                  -- all 516 are an external test set for our model
    source_image         text not null,           -- IDRiD file name, e.g. IDRiD_001 (repeats across folders)
    eye                  text not null check (eye in ('left', 'right')),  -- DERIVED from the optic-disc side
    eye_method           text,                    -- auto_optic_disc | manual_review
    age                  smallint not null check (age between 0 and 120), -- SYNTHETIC
    patient_id_synthetic boolean not null default true,
    age_synthetic        boolean not null default true,
    true_grade           smallint check (true_grade between 0 and 4),     -- IDRiD reference grade (ICDR 0-4)
    dme_grade            smallint check (dme_grade between 0 and 2),      -- IDRiD risk of macular edema
    image_path         text not null,             -- object path inside the storage bucket
    source_sha256      text,                      -- SHA-256 of the original IDRiD file (duplicate guard)
    width              integer,
    height             integer,
    -- Filled by scripts/score_supabase.py or by the API (image_id given):
    pred_grade         smallint check (pred_grade between 0 and 4),  -- NULL if ungradable
    pred_status        text check (pred_status in ('graded', 'ungradable')),
    probabilities      jsonb,                     -- {"No DR": 0.91, "Mild NPDR": 0.05, ...} (temperature-scaled)
    p_referable        real,                      -- P(grade >= 2)
    pred_uncertain     boolean,
    quality_tier       text,                      -- ok | poor | unusable
    model_version      text,                      -- e.g. clean_v1_A_ce_512@<sha256 prefix of weights>
    predicted_at       timestamptz,
    created_at         timestamptz not null default now()
);

-- Duplicate guard. ADD COLUMN covers tables created before this column existed. Creating a unique
-- index FAILS if duplicates are already there: run
--   python scripts/upload_idrid_to_supabase.py --check
-- first, remove what it reports, then re-run this file.
alter table public.fundus_images add column if not exists source_sha256 text;
create unique index if not exists fundus_images_source_uidx
    on public.fundus_images (dataset, source_folder, source_image);   -- same IDRiD file twice
create unique index if not exists fundus_images_sha_uidx
    on public.fundus_images (source_sha256);                          -- same photo content twice
create unique index if not exists fundus_images_path_uidx
    on public.fundus_images (image_path);                             -- two rows, one stored image

create index if not exists fundus_images_eye_idx   on public.fundus_images (eye);
create index if not exists fundus_images_age_idx   on public.fundus_images (age);
create index if not exists fundus_images_grade_idx on public.fundus_images (pred_grade);

-- 2. Physician review (accept / override + comment + timestamp) ------------------------------
-- Skip this block if Lovable already created an equivalent table.
create table if not exists public.reviews (
    id           bigint generated always as identity primary key,
    image_id     text not null references public.fundus_images (image_id) on delete cascade,
    model_grade  smallint,                         -- what the model said when the doctor looked
    model_version text,
    decision     text not null check (decision in ('accept', 'override')),
    final_grade  smallint not null check (final_grade between 0 and 4),
    comment      text,
    reviewer     text,
    created_at   timestamptz not null default now()
);
create index if not exists reviews_image_idx on public.reviews (image_id, created_at desc);

-- 3. Row-level security ----------------------------------------------------------------------
-- The upload script and the API use the service-role key, which bypasses RLS.
-- The Lovable frontend uses the anon (publishable) key, so it needs explicit policies.
-- DEMO ONLY: open data (IDRiD, CC BY 4.0), no login. With real patient data you would require
-- `to authenticated` plus per-clinic rules instead of `to anon`.
alter table public.fundus_images enable row level security;
alter table public.reviews       enable row level security;

drop policy if exists "demo read images"   on public.fundus_images;
create policy "demo read images"   on public.fundus_images for select to anon, authenticated using (true);

drop policy if exists "demo read reviews"  on public.reviews;
create policy "demo read reviews"  on public.reviews       for select to anon, authenticated using (true);

drop policy if exists "demo write reviews" on public.reviews;
create policy "demo write reviews" on public.reviews       for insert to anon, authenticated with check (true);

-- 4. Storage bucket read access (only needed if the bucket is PRIVATE) -----------------------
-- Lets the frontend create signed URLs for images in the bucket. A public bucket needs nothing.
-- drop policy if exists "demo read fundus objects" on storage.objects;
-- create policy "demo read fundus objects" on storage.objects for select to anon, authenticated
--     using (bucket_id = 'fundus-images');
