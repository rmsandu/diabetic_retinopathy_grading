create type public.app_role as enum ('admin','clinician');

create table public.user_roles (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references auth.users(id) on delete cascade not null,
  role public.app_role not null,
  unique (user_id, role)
);
grant select on public.user_roles to authenticated;
grant all on public.user_roles to service_role;
alter table public.user_roles enable row level security;

create or replace function public.has_role(_user_id uuid, _role public.app_role)
returns boolean language sql stable security definer set search_path = public
as $$ select exists (select 1 from public.user_roles where user_id = _user_id and role = _role) $$;

create policy "Users read own roles" on public.user_roles for select to authenticated
  using (user_id = auth.uid() or public.has_role(auth.uid(),'admin'));

revoke execute on function public.has_role(uuid, public.app_role) from public, anon;
grant execute on function public.has_role(uuid, public.app_role) to authenticated, service_role;

create table public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text not null default '',
  doctor_id text not null default '',
  created_at timestamptz not null default now()
);
grant select, insert, update on public.profiles to authenticated;
grant all on public.profiles to service_role;
alter table public.profiles enable row level security;
create policy "Own profile read" on public.profiles for select to authenticated using (id = auth.uid() or public.has_role(auth.uid(),'admin'));
create policy "Own profile insert" on public.profiles for insert to authenticated with check (id = auth.uid());
create policy "Own profile update" on public.profiles for update to authenticated using (id = auth.uid()) with check (id = auth.uid());

create or replace function public.handle_new_user()
returns trigger language plpgsql security definer set search_path = public
as $$
begin
  insert into public.profiles (id, full_name)
  values (new.id, coalesce(new.raw_user_meta_data->>'full_name', new.raw_user_meta_data->>'name', ''))
  on conflict (id) do nothing;
  insert into public.user_roles (user_id, role) values (new.id, 'clinician') on conflict do nothing;
  if not exists (select 1 from public.user_roles where role = 'admin') then
    insert into public.user_roles (user_id, role) values (new.id, 'admin') on conflict do nothing;
  end if;
  return new;
end $$;
create trigger on_auth_user_created after insert on auth.users
  for each row execute function public.handle_new_user();

create table public.cases (
  image_id text primary key,
  dataset text not null default 'IDRiD',
  split text,
  storage_path text,
  image_url text,
  patient_id text,
  eye text,
  age int,
  is_sample boolean not null default false,
  created_at timestamptz not null default now()
);
grant select, insert, update, delete on public.cases to authenticated;
grant all on public.cases to service_role;
alter table public.cases enable row level security;
create policy "Signed-in read cases" on public.cases for select to authenticated using (true);
create policy "Admins manage cases" on public.cases for all to authenticated
  using (public.has_role(auth.uid(),'admin')) with check (public.has_role(auth.uid(),'admin'));

create table public.grades (
  id uuid primary key default gen_random_uuid(),
  image_id text not null references public.cases(image_id) on delete cascade,
  user_id uuid not null,
  doctor_id text not null,
  clinician_name text not null default '',
  image_quality text not null check (image_quality in ('good','adequate','ungradable')),
  grade smallint check (grade between 0 and 4),
  lesions text[] not null default '{}',
  referable boolean,
  comment text not null default '',
  graded_at timestamptz not null default now(),
  unique (image_id, user_id)
);
grant select, insert, update on public.grades to authenticated;
grant all on public.grades to service_role;
alter table public.grades enable row level security;
create policy "Own grades read" on public.grades for select to authenticated using (user_id = auth.uid() or public.has_role(auth.uid(),'admin'));
create policy "Own grades insert" on public.grades for insert to authenticated with check (user_id = auth.uid());
create policy "Own grades update" on public.grades for update to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

create table public.grade_modifications (
  id uuid primary key default gen_random_uuid(),
  image_id text not null references public.cases(image_id) on delete cascade,
  user_id uuid not null,
  doctor_id text not null,
  clinician_name text not null default '',
  image_quality text not null,
  grade smallint,
  lesions text[] not null default '{}',
  referable boolean,
  comment text not null default '',
  created_at timestamptz not null default now()
);
grant select, insert on public.grade_modifications to authenticated;
grant all on public.grade_modifications to service_role;
alter table public.grade_modifications enable row level security;
create policy "Own history read" on public.grade_modifications for select to authenticated using (user_id = auth.uid() or public.has_role(auth.uid(),'admin'));
create policy "Own history insert" on public.grade_modifications for insert to authenticated with check (user_id = auth.uid());

create table public.ai_scores (
  image_id text primary key references public.cases(image_id) on delete cascade,
  grade smallint not null check (grade between 0 and 4),
  confidence real not null,
  model_version text not null,
  scored_at timestamptz not null default now()
);
grant select on public.ai_scores to authenticated;
grant all on public.ai_scores to service_role;
alter table public.ai_scores enable row level security;
create policy "AI score after own grade" on public.ai_scores for select to authenticated using (
  public.has_role(auth.uid(),'admin')
  or exists (select 1 from public.grades g where g.image_id = ai_scores.image_id and g.user_id = auth.uid())
);

create table public.ground_truth (
  image_id text primary key references public.cases(image_id) on delete cascade,
  dr_grade smallint not null check (dr_grade between 0 and 4),
  dme_risk smallint check (dme_risk between 0 and 2)
);
grant select, insert, update, delete on public.ground_truth to authenticated;
grant all on public.ground_truth to service_role;
alter table public.ground_truth enable row level security;
create policy "Admins only truth" on public.ground_truth for all to authenticated
  using (public.has_role(auth.uid(),'admin')) with check (public.has_role(auth.uid(),'admin'));

insert into public.cases (image_id, dataset, split, image_url, patient_id, eye, age, is_sample) values
 ('1001_left','Synthetic sample','sample','/sample-fundus/1001_left.png','1001','left',54,true),
 ('1001_right','Synthetic sample','sample','/sample-fundus/1001_right.png','1001','right',54,true),
 ('1002_left','Synthetic sample','sample','/sample-fundus/1002_left.png','1002','left',67,true),
 ('1002_right','Synthetic sample','sample','/sample-fundus/1002_right.png','1002','right',67,true),
 ('1003_left','Synthetic sample','sample','/sample-fundus/1003_left.png','1003','left',49,true),
 ('1003_right','Synthetic sample','sample','/sample-fundus/1003_right.png','1003','right',49,true);
insert into public.ai_scores (image_id, grade, confidence, model_version) values
 ('1001_left',0,0.91,'custom-dr-v1'),('1001_right',1,0.84,'custom-dr-v1'),('1002_left',2,0.88,'custom-dr-v1'),
 ('1002_right',3,0.82,'custom-dr-v1'),('1003_left',1,0.79,'custom-dr-v1'),('1003_right',4,0.93,'custom-dr-v1');