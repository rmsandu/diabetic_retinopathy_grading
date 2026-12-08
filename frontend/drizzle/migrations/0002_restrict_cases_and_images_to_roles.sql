DROP POLICY IF EXISTS "Signed-in read cases" ON public.cases;
CREATE POLICY "Clinicians and admins read cases" ON public.cases FOR SELECT TO authenticated
USING (public.has_role(auth.uid(), 'clinician'::public.app_role) OR public.has_role(auth.uid(), 'admin'::public.app_role));

DROP POLICY IF EXISTS "Signed-in view fundus images" ON storage.objects;
CREATE POLICY "Clinicians and admins view fundus images" ON storage.objects FOR SELECT TO authenticated
USING (bucket_id = 'fundus-images' AND (public.has_role(auth.uid(), 'clinician'::public.app_role) OR public.has_role(auth.uid(), 'admin'::public.app_role)));