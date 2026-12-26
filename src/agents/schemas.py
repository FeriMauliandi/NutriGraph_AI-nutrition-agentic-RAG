from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class IntentClassification(BaseModel):
    intent: Literal["track_diet", "general_chat"] = Field(
        description=(
            "Pilih 'track_diet' JIKA pengguna menyebutkan detail makanan yang mereka konsumsi. "
            "Pilih 'general_chat' JIKA pengguna hanya menyapa, basa-basi, atau bertanya seputar "
            "nutrisi secara umum."
        )
    )


class FoodItem(BaseModel):
    asli: str = Field(min_length=1, description="Nama makanan/minuman dalam bahasa Indonesia")
    english: str = Field(default="", description="Terjemahan bahasa Inggris")
    quantity: float = Field(default=1.0, gt=0, description="Jumlah porsi/satuan")
    unit: str = Field(
        default="",
        description=(
            "Satuan: porsi, piring, mangkuk, potong, lembar, butir, buah, gelas, "
            "sdm, sdt, gram, kg. Kosongkan bila tidak disebutkan."
        ),
    )

    @field_validator("asli", "english", "unit")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        return str(value or "").strip()

    @model_validator(mode="after")
    def _fill_english(self) -> "FoodItem":
        if not self.english:
            self.english = self.asli
        return self


class ExtractionResult(BaseModel):
    items: List[FoodItem] = Field(default_factory=list, description="Daftar item yang diekstrak")

    @field_validator("items")
    @classmethod
    def _deduplicate(cls, items: List[FoodItem]) -> List[FoodItem]:
        seen: set[str] = set()
        unique: List[FoodItem] = []
        for item in items:
            key = item.asli.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique


class NutritionItem(BaseModel):
    name: str = Field(description="Nama makanan/minuman")
    quantity: float = Field(default=1.0, ge=0.01, description="Jumlah porsi/satuan")
    unit: Optional[str] = Field(default=None, description="Satuan porsi (mis. porsi, lembar)")
    grams: Optional[float] = Field(default=None, ge=0, description="Perkiraan berat dalam gram")
    calories: Optional[float] = Field(default=None, ge=0)
    protein_g: Optional[float] = Field(default=None, ge=0)
    carbs_g: Optional[float] = Field(default=None, ge=0)
    fat_g: Optional[float] = Field(default=None, ge=0)
    source: Optional[str] = None


class NutritionNarrative(BaseModel):
    """Bagian yang ditulis LLM. Sengaja tanpa angka gizi: angka dihitung kode."""

    summary: str = Field(description="Ringkasan singkat hasil analisis gizi")
    assessment: str = Field(description="Penilaian apakah asupan sudah ideal")
    recommendations: List[str] = Field(default_factory=list)


class NutritionAnalysis(BaseModel):
    """Output terstruktur untuk API/UI: narasi LLM + angka hasil hitungan kode."""

    summary: str = Field(description="Ringkasan singkat hasil analisis gizi")
    items: List[NutritionItem] = Field(default_factory=list)
    total_calories: float = Field(default=0.0, ge=0)
    total_protein_g: float = Field(default=0.0, ge=0)
    total_carbs_g: float = Field(default=0.0, ge=0)
    total_fat_g: Optional[float] = Field(default=None, ge=0)
    portion_notes: List[str] = Field(
        default_factory=list,
        description="Asumsi porsi/gram yang dipakai (transparansi ke pengguna)",
    )
    assessment: str = Field(description="Penilaian apakah asupan sudah ideal")
    recommendations: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
