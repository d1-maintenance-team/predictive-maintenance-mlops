import brandJson from "../../config/brand.json";

export const PROJECT_NAME: string = brandJson.name;
export const PROJECT_SLOGAN: string = brandJson.slogan;
export const PROJECT_SLOGAN_FR: string = brandJson.slogan_fr;
export const PROJECT_SUBTITLE_FR: string = brandJson.subtitle;
export const PROJECT_SUBTITLE_EN: string = brandJson.subtitle_en;
export const TEAM_NAMES: string[] = brandJson.team;
export const INSTITUTION: string = brandJson.institution;
export const TEAM_LINE: string = `${PROJECT_NAME} · ${TEAM_NAMES.join(" · ")} · ${INSTITUTION}`;
