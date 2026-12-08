export type Json =
  | string
  | number
  | boolean
  | null
  | { [key: string]: Json | undefined }
  | Json[]

export type Database = {
  // Allows to automatically instantiate createClient with right options
  // instead of createClient<Database, { PostgrestVersion: 'XX' }>(URL, KEY)
  __InternalSupabase: {
    PostgrestVersion: "17.1"
  }
  public: {
    Tables: {
      ai_scores: {
        Row: {
          confidence: number
          grade: number
          image_id: string
          model_version: string
          scored_at: string
        }
        ComputedFields: never
        Insert: {
          confidence: number
          grade: number
          image_id: string
          model_version: string
          scored_at?: string
        }
        Update: {
          confidence?: number
          grade?: number
          image_id?: string
          model_version?: string
          scored_at?: string
        }
        Relationships: [
          {
            foreignKeyName: "ai_scores_image_id_fkey"
            columns: ["image_id"]
            isOneToOne: true
            referencedRelation: "cases"
            referencedColumns: ["image_id"]
          },
        ]
      }
      cases: {
        Row: {
          age: number | null
          created_at: string
          dataset: string
          eye: string | null
          image_id: string
          image_url: string | null
          is_sample: boolean
          patient_id: string | null
          split: string | null
          storage_path: string | null
        }
        ComputedFields: never
        Insert: {
          age?: number | null
          created_at?: string
          dataset?: string
          eye?: string | null
          image_id: string
          image_url?: string | null
          is_sample?: boolean
          patient_id?: string | null
          split?: string | null
          storage_path?: string | null
        }
        Update: {
          age?: number | null
          created_at?: string
          dataset?: string
          eye?: string | null
          image_id?: string
          image_url?: string | null
          is_sample?: boolean
          patient_id?: string | null
          split?: string | null
          storage_path?: string | null
        }
        Relationships: []
      }
      grade_modifications: {
        Row: {
          clinician_name: string
          comment: string
          created_at: string
          doctor_id: string
          grade: number | null
          id: string
          image_id: string
          image_quality: string
          lesions: string[]
          referable: boolean | null
          user_id: string
        }
        ComputedFields: never
        Insert: {
          clinician_name?: string
          comment?: string
          created_at?: string
          doctor_id: string
          grade?: number | null
          id?: string
          image_id: string
          image_quality: string
          lesions?: string[]
          referable?: boolean | null
          user_id: string
        }
        Update: {
          clinician_name?: string
          comment?: string
          created_at?: string
          doctor_id?: string
          grade?: number | null
          id?: string
          image_id?: string
          image_quality?: string
          lesions?: string[]
          referable?: boolean | null
          user_id?: string
        }
        Relationships: [
          {
            foreignKeyName: "grade_modifications_image_id_fkey"
            columns: ["image_id"]
            isOneToOne: false
            referencedRelation: "cases"
            referencedColumns: ["image_id"]
          },
        ]
      }
      grades: {
        Row: {
          clinician_name: string
          comment: string
          doctor_id: string
          grade: number | null
          graded_at: string
          id: string
          image_id: string
          image_quality: string
          lesions: string[]
          referable: boolean | null
          user_id: string
        }
        ComputedFields: never
        Insert: {
          clinician_name?: string
          comment?: string
          doctor_id: string
          grade?: number | null
          graded_at?: string
          id?: string
          image_id: string
          image_quality: string
          lesions?: string[]
          referable?: boolean | null
          user_id: string
        }
        Update: {
          clinician_name?: string
          comment?: string
          doctor_id?: string
          grade?: number | null
          graded_at?: string
          id?: string
          image_id?: string
          image_quality?: string
          lesions?: string[]
          referable?: boolean | null
          user_id?: string
        }
        Relationships: [
          {
            foreignKeyName: "grades_image_id_fkey"
            columns: ["image_id"]
            isOneToOne: false
            referencedRelation: "cases"
            referencedColumns: ["image_id"]
          },
        ]
      }
      ground_truth: {
        Row: {
          dme_risk: number | null
          dr_grade: number
          image_id: string
        }
        ComputedFields: never
        Insert: {
          dme_risk?: number | null
          dr_grade: number
          image_id: string
        }
        Update: {
          dme_risk?: number | null
          dr_grade?: number
          image_id?: string
        }
        Relationships: [
          {
            foreignKeyName: "ground_truth_image_id_fkey"
            columns: ["image_id"]
            isOneToOne: true
            referencedRelation: "cases"
            referencedColumns: ["image_id"]
          },
        ]
      }
      profiles: {
        Row: {
          created_at: string
          doctor_id: string
          full_name: string
          id: string
        }
        ComputedFields: never
        Insert: {
          created_at?: string
          doctor_id?: string
          full_name?: string
          id: string
        }
        Update: {
          created_at?: string
          doctor_id?: string
          full_name?: string
          id?: string
        }
        Relationships: []
      }
      user_roles: {
        Row: {
          id: string
          role: Database["public"]["Enums"]["app_role"]
          user_id: string
        }
        ComputedFields: never
        Insert: {
          id?: string
          role: Database["public"]["Enums"]["app_role"]
          user_id: string
        }
        Update: {
          id?: string
          role?: Database["public"]["Enums"]["app_role"]
          user_id?: string
        }
        Relationships: []
      }
    }
    Views: {
      [_ in never]: never
    }
    Functions: {
      has_role: {
        Args: {
          _role: Database["public"]["Enums"]["app_role"]
          _user_id: string
        }
        Returns: boolean
      }
    }
    Enums: {
      app_role: "admin" | "clinician"
    }
    CompositeTypes: {
      [_ in never]: never
    }
  }
}

type DatabaseWithoutInternals = Omit<Database, "__InternalSupabase">

type DefaultSchema = DatabaseWithoutInternals[Extract<keyof Database, "public">]

export type Tables<
  DefaultSchemaTableNameOrOptions extends
    | keyof (DefaultSchema["Tables"] & DefaultSchema["Views"])
    | { schema: keyof DatabaseWithoutInternals },
  TableName extends (DefaultSchemaTableNameOrOptions extends {
    schema: keyof DatabaseWithoutInternals
  }
    ? keyof (DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"] &
        DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Views"])
    : never) = never,
> = DefaultSchemaTableNameOrOptions extends {
  schema: keyof DatabaseWithoutInternals
}
  ? (DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"] &
      DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Views"])[TableName] extends {
      Row: infer R
    }
    ? R
    : never
  : DefaultSchemaTableNameOrOptions extends keyof (DefaultSchema["Tables"] &
        DefaultSchema["Views"])
    ? (DefaultSchema["Tables"] &
        DefaultSchema["Views"])[DefaultSchemaTableNameOrOptions] extends {
        Row: infer R
      }
      ? R
      : never
    : never

export type TablesInsert<
  DefaultSchemaTableNameOrOptions extends
    | keyof DefaultSchema["Tables"]
    | { schema: keyof DatabaseWithoutInternals },
  TableName extends (DefaultSchemaTableNameOrOptions extends {
    schema: keyof DatabaseWithoutInternals
  }
    ? keyof DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"]
    : never) = never,
> = DefaultSchemaTableNameOrOptions extends {
  schema: keyof DatabaseWithoutInternals
}
  ? DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"][TableName] extends {
      Insert: infer I
    }
    ? I
    : never
  : DefaultSchemaTableNameOrOptions extends keyof DefaultSchema["Tables"]
    ? DefaultSchema["Tables"][DefaultSchemaTableNameOrOptions] extends {
        Insert: infer I
      }
      ? I
      : never
    : never

export type TablesUpdate<
  DefaultSchemaTableNameOrOptions extends
    | keyof DefaultSchema["Tables"]
    | { schema: keyof DatabaseWithoutInternals },
  TableName extends (DefaultSchemaTableNameOrOptions extends {
    schema: keyof DatabaseWithoutInternals
  }
    ? keyof DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"]
    : never) = never,
> = DefaultSchemaTableNameOrOptions extends {
  schema: keyof DatabaseWithoutInternals
}
  ? DatabaseWithoutInternals[DefaultSchemaTableNameOrOptions["schema"]]["Tables"][TableName] extends {
      Update: infer U
    }
    ? U
    : never
  : DefaultSchemaTableNameOrOptions extends keyof DefaultSchema["Tables"]
    ? DefaultSchema["Tables"][DefaultSchemaTableNameOrOptions] extends {
        Update: infer U
      }
      ? U
      : never
    : never

export type Enums<
  DefaultSchemaEnumNameOrOptions extends
    | keyof DefaultSchema["Enums"]
    | { schema: keyof DatabaseWithoutInternals },
  EnumName extends (DefaultSchemaEnumNameOrOptions extends {
    schema: keyof DatabaseWithoutInternals
  }
    ? keyof DatabaseWithoutInternals[DefaultSchemaEnumNameOrOptions["schema"]]["Enums"]
    : never) = never,
> = DefaultSchemaEnumNameOrOptions extends {
  schema: keyof DatabaseWithoutInternals
}
  ? DatabaseWithoutInternals[DefaultSchemaEnumNameOrOptions["schema"]]["Enums"][EnumName]
  : DefaultSchemaEnumNameOrOptions extends keyof DefaultSchema["Enums"]
    ? DefaultSchema["Enums"][DefaultSchemaEnumNameOrOptions]
    : never

export type CompositeTypes<
  PublicCompositeTypeNameOrOptions extends
    | keyof DefaultSchema["CompositeTypes"]
    | { schema: keyof DatabaseWithoutInternals },
  CompositeTypeName extends (PublicCompositeTypeNameOrOptions extends {
    schema: keyof DatabaseWithoutInternals
  }
    ? keyof DatabaseWithoutInternals[PublicCompositeTypeNameOrOptions["schema"]]["CompositeTypes"]
    : never) = never,
> = PublicCompositeTypeNameOrOptions extends {
  schema: keyof DatabaseWithoutInternals
}
  ? DatabaseWithoutInternals[PublicCompositeTypeNameOrOptions["schema"]]["CompositeTypes"][CompositeTypeName]
  : PublicCompositeTypeNameOrOptions extends keyof DefaultSchema["CompositeTypes"]
    ? DefaultSchema["CompositeTypes"][PublicCompositeTypeNameOrOptions]
    : never

export const Constants = {
  public: {
    Enums: {
      app_role: ["admin", "clinician"],
    },
  },
} as const
