use super::*;

/// The real field type of a derived field type.
pub(crate) fn derived_indexed_type(ty: quorix_index::DerivedFieldType) -> FieldType {
    match ty {
        quorix_index::DerivedFieldType::Keyword => FieldType::Keyword,
        quorix_index::DerivedFieldType::Text => FieldType::Text,
        quorix_index::DerivedFieldType::Long => FieldType::Long,
        quorix_index::DerivedFieldType::Float => FieldType::Float,
        quorix_index::DerivedFieldType::Double => FieldType::Double,
        quorix_index::DerivedFieldType::Boolean => FieldType::Boolean,
        quorix_index::DerivedFieldType::Date => FieldType::Date,
        quorix_index::DerivedFieldType::Ip => FieldType::Ip,
        quorix_index::DerivedFieldType::GeoPoint => FieldType::GeoPoint,
        quorix_index::DerivedFieldType::Object => FieldType::Object,
    }
}

pub(crate) fn derived_typed_field(
    name: &str,
    spec: &quorix_index::DerivedFieldSpec,
) -> FieldMapping {
    derived_typed_field_with(name, spec, &BTreeMap::new())
}

/// The field of a derived field; `inferred` holds the sub-fields of an `object` that its
/// `properties` do not declare.
pub(crate) fn derived_typed_field_with(
    name: &str,
    spec: &quorix_index::DerivedFieldSpec,
    inferred: &BTreeMap<String, quorix_index::DerivedFieldType>,
) -> FieldMapping {
    let mut field = FieldMapping::new(name, derived_indexed_type(spec.field_type));
    if spec.field_type == quorix_index::DerivedFieldType::Object {
        for (sub, ty) in inferred {
            field.sub_fields.insert(
                sub.clone(),
                FieldMapping::new(sub, derived_indexed_type(*ty)),
            );
        }
        for (sub, ty) in &spec.properties {
            if let Ok(ty) = quorix_index::DerivedFieldType::parse(ty) {
                field.sub_fields.insert(
                    sub.clone(),
                    FieldMapping::new(sub, derived_indexed_type(ty)),
                );
            }
        }
    }
    field
}

/// `mapping` with its derived fields replaced by the real fields they are indexed as, so that
/// queries are prepared for the type of the values.
pub(crate) fn mapping_with_derived_types(
    mapping: &IndexMapping,
    derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
) -> IndexMapping {
    let mut out = mapping.clone();
    for (name, spec) in derived {
        out.fields
            .insert(name.clone(), derived_typed_field(name, spec));
    }
    out
}
