mod cache_kv;
mod gemma_model;
mod tokener;
mod utils;

use gemma_model::Gemma3RustFast;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --- Exécution ---
    // Remplacez par le chemin local de votre modèle (ex: "../../../modelsIA/gemma3_1b")
    let model_path = "../../modelsIA/gemma3_1b";

    let mut model = Gemma3RustFast::new(model_path)?;
    println!("Modèle Gemma 3 chargé avec succès !");

    let result = model.generate(
        "Quelle est la capitale de la France ?",
        Some("Sois bref et précis."), // system_prompt
        60,   // max_new_tokens
        0.7,  // temperature
        50,   // top_k
        0.9,  // top_p
        1.1,  // repetition_penalty
    )?;

    println!("Résultat de la génération : {}", result);

    Ok(())
}