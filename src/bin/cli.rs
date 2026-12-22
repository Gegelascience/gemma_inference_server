

use gemma_inference_server::inference::Gemma3RustFast;


fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --- Exécution ---
    // Remplacez par le chemin local de votre modèle (ex: "../../../modelsIA/gemma3_1b")
    let _ = dotenvy::dotenv();
    let model_path = std::env::var("MODEL_PATH").unwrap();

    let mut model = Gemma3RustFast::new(model_path)?;
    println!("Modèle Gemma 3 chargé avec succès !");

    let max_new_tokens = 60;
    let temperature = 0.7;
    let top_k = 50;
    let top_p = 0.9;
    let repetition_penalty = 1.1;
    let max_context_len = 512;

    let result = model.generate(
        "Quelle est la capitale de la France ?",
        Some("Sois bref et précis."), // system_prompt
        max_new_tokens,   // max_new_tokens
        temperature,  // temperature
        top_k,   // top_k
        top_p,  // top_p
        repetition_penalty,  // repetition_penalty
    )?;

    println!("Résultat de la génération : {}", result);

    let _ =model.chat(Some("Sois bref"),max_context_len, max_new_tokens, temperature, top_k, top_p, repetition_penalty);

    Ok(())
}