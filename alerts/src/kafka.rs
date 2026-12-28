use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use rdkafka::ClientConfig;
use rdkafka::client::ClientContext;
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::producer::{BaseRecord, DeliveryResult, Producer, ProducerContext, ThreadedProducer};

use crate::Error;

const PATIENCE: u64 = 60_000;

pub struct Topic {
    producer: ThreadedProducer<Lost>,
    name: String,
}

#[derive(Default)]
struct Lost(Mutex<Option<KafkaError>>);

impl Lost {
    fn take(&self) -> Option<KafkaError> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

impl ClientContext for Lost {}

impl ProducerContext for Lost {
    type DeliveryOpaque = ();

    fn delivery(&self, result: &DeliveryResult<'_>, (): ()) {
        if let Err((why, _)) = result {
            let mut first = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            first.get_or_insert_with(|| why.clone());
        }
    }
}

impl Topic {
    /// `settings` are those of librdkafka, such as `bootstrap.servers`.
    pub fn new(name: &str, settings: &[(String, String)]) -> Result<Topic, Error> {
        let mut config = ClientConfig::new();
        config
            .set("enable.idempotence", "true")
            .set("compression.type", "zstd")
            .set("linger.ms", "5")
            .set("message.max.bytes", "4000000")
            .set("message.timeout.ms", (PATIENCE - 5_000).to_string());
        config.extend(settings.iter().cloned());
        Ok(Topic {
            producer: config.create_with_context(Lost::default())?,
            name: name.into(),
        })
    }

    /// With the settings of a Kafka client properties file: a `name=value` in each line.
    pub fn open(name: &str, file: &Path) -> Result<Topic, Error> {
        Self::new(name, &properties(&std::fs::read_to_string(file)?))
    }

    /// Sends messages with their keys. When this succeeds, the brokers have them all.
    pub fn send(&self, messages: &[(i64, Vec<u8>)]) -> Result<(), Error> {
        self.producer.context().take();
        for (key, message) in messages {
            let key = key.to_string();
            let mut record = BaseRecord::to(&self.name).key(&key).payload(message);
            while let Err((why, back)) = self.producer.send(record) {
                if why != KafkaError::MessageProduction(RDKafkaErrorCode::QueueFull) {
                    return Err(why.into());
                }
                record = back;
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        self.producer.flush(Duration::from_millis(PATIENCE))?;
        self.producer
            .context()
            .take()
            .map_or(Ok(()), |why| Err(why.into()))
    }
}

fn properties(text: &str) -> Vec<(String, String)> {
    let lines = text.lines().map(str::trim);
    lines
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once('='))
        .map(|(name, value)| (name.trim().to_string(), value.trim().to_string()))
        .filter(|(name, _)| !name.starts_with("group.") && !name.starts_with("auto.offset."))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_properties_is_read() {
        let text = "# from RAPID\nbootstrap.servers=a:9092,b:9092\n\nsasl.password = x=y \ngroup.id=me-main\n";
        let pair = |name: &str, value: &str| (name.to_string(), value.to_string());
        let expected = [
            pair("bootstrap.servers", "a:9092,b:9092"),
            pair("sasl.password", "x=y"),
        ];
        assert_eq!(properties(text), expected);
    }

    #[test]
    fn a_topic_without_brokers_loses_nothing_in_silence() {
        let settings = [
            ("bootstrap.servers", "127.0.0.1:1"),
            ("message.timeout.ms", "300"),
        ];
        let settings = settings.map(|(name, value)| (name.to_string(), value.to_string()));
        let topic = Topic::new("alerts", &settings).unwrap();
        assert!(topic.send(&[(1, vec![0])]).is_err());
    }
}
