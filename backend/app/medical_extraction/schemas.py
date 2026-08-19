# backend/schemas.py

from pydantic import BaseModel
from typing import Optional, List, Any, Dict


class PatientInfo(BaseModel):
    name: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    date_of_birth: Optional[str] = None
    contact_number: Optional[str] = None
    address: Optional[str] = None
    patient_id: Optional[str] = None
    blood_group: Optional[str] = None


class Vitals(BaseModel):
    blood_pressure: Optional[str] = None
    heart_rate: Optional[str] = None
    temperature: Optional[str] = None
    respiratory_rate: Optional[str] = None
    oxygen_saturation: Optional[str] = None
    weight: Optional[str] = None
    height: Optional[str] = None
    bmi: Optional[str] = None
    pulse: Optional[str] = None
    blood_glucose: Optional[str] = None


class Drug(BaseModel):
    name: Optional[str] = None
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    duration: Optional[str] = None
    instructions: Optional[str] = None


class Investigation(BaseModel):
    test_name: Optional[str] = None
    result: Optional[str] = None
    normal_range: Optional[str] = None
    unit: Optional[str] = None
    status: Optional[str] = None


class Prescription(BaseModel):
    medicine_name: Optional[str] = None
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    instructions: Optional[str] = None


class DoctorInfo(BaseModel):
    name: Optional[str] = None
    specialization: Optional[str] = None
    registration_number: Optional[str] = None
    hospital: Optional[str] = None
    contact: Optional[str] = None


class MedicalJSON(BaseModel):
    patient_info: Optional[PatientInfo] = None
    vitals: Optional[Vitals] = None
    chief_complaint: Optional[str] = None
    history_of_present_illness: Optional[str] = None
    past_medical_history: Optional[List[str]] = None
    family_history: Optional[str] = None
    social_history: Optional[str] = None
    allergies: Optional[List[str]] = None
    symptoms: Optional[List[str]] = None
    diagnosis: Optional[List[str]] = None
    differential_diagnosis: Optional[List[str]] = None
    drugs: Optional[List[Drug]] = None
    investigations: Optional[List[Investigation]] = None
    prescription: Optional[List[Prescription]] = None
    doctor_info: Optional[DoctorInfo] = None
    follow_up: Optional[str] = None
    advice: Optional[List[str]] = None
    date_of_visit: Optional[str] = None
    extra_fields: Optional[Dict[str, Any]] = None


class ExtractRequest(BaseModel):
    paragraph: str


class ExtractResponse(BaseModel):
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    raw_output: Optional[str] = None