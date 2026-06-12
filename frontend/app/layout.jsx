import "./globals.css";

export const metadata = {
  title: "MediBot — MediAssist Health Network",
  description: "Internal RAG assistant with RBAC",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
