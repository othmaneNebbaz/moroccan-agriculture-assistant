import React, { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  FlatList,
  KeyboardAvoidingView,
  Modal,
  Platform,
  SafeAreaView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import { StatusBar } from "expo-status-bar";

// Sur émulateur Android, localhost du PC est accessible via 10.0.2.2.
// Sur téléphone physique (Expo Go), remplacez par l'IP locale de votre PC (ex: http://192.168.1.15:8000).
const API_BASE_URL =
  Platform.OS === "android" ? "http://192.168.2.122:8000" : "http://localhost:8000";

const STORAGE_KEY = "@moroccan_agriculture_conversations";

const WELCOME_MESSAGE = {
  id: "welcome",
  role: "assistant",
  text: "Salam ! Je suis l'Assistant Agriculture Marocaine. Posez-moi vos questions sur les cultures, l'élevage, les précipitations ou la pêche au Maroc.",
  sources: [],
};

const createNewConversation = () => ({
  id: `${Date.now()}`,
  title: "Nouvelle conversation",
  updatedAt: Date.now(),
  messages: [WELCOME_MESSAGE],
});

export default function App() {
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [historyVisible, setHistoryVisible] = useState(false);

  const [inputText, setInputText] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const flatListRef = useRef(null);

  // Charge les conversations sauvegardées au démarrage
  useEffect(() => {
    const loadConversations = async () => {
      try {
        const raw = await AsyncStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed) && parsed.length > 0) {
            const sorted = [...parsed].sort((a, b) => b.updatedAt - a.updatedAt);
            setConversations(sorted);
            setActiveId(sorted[0].id);
            setIsLoaded(true);
            return;
          }
        }
      } catch (err) {
        console.warn("Erreur lecture AsyncStorage:", err);
      }
      const initial = createNewConversation();
      setConversations([initial]);
      setActiveId(initial.id);
      setIsLoaded(true);
    };

    loadConversations();
  }, []);

  // Sauvegarde automatiquement les conversations dans AsyncStorage
  useEffect(() => {
    if (!isLoaded) return;
    AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(conversations)).catch((err) =>
      console.warn("Erreur sauvegarde AsyncStorage:", err)
    );
  }, [conversations, isLoaded]);

  const activeConversation =
    conversations.find((c) => c.id === activeId) || conversations[0];
  const messages = activeConversation ? activeConversation.messages : [];

  const handleNewChat = () => {
    if (loading) return;
    const fresh = createNewConversation();
    setConversations((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    setErrorMsg("");
    setHistoryVisible(false);
  };

  const handleSelectChat = (id) => {
    setActiveId(id);
    setErrorMsg("");
    setHistoryVisible(false);
  };

  const handleDeleteChat = (id) => {
    setConversations((prev) => {
      const remaining = prev.filter((c) => c.id !== id);
      if (remaining.length === 0) {
        const fresh = createNewConversation();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeId) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
  };

  const sendQuestion = async () => {
    const question = inputText.trim();
    if (!question || loading || !activeConversation) return;

    const currentConvId = activeConversation.id;

    // Prépare l'historique précédent (sans le message d'accueil)
    const history = activeConversation.messages
      .filter((msg) => msg.id !== "welcome")
      .map((msg) => ({
        role: msg.role,
        content: msg.text,
      }));

    const userMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      text: question,
      sources: [],
    };

    const autoTitle =
      activeConversation.title === "Nouvelle conversation"
        ? question.slice(0, 30) + (question.length > 30 ? "..." : "")
        : activeConversation.title;

    setConversations((prev) =>
      prev.map((conv) =>
        conv.id === currentConvId
          ? {
              ...conv,
              title: autoTitle,
              updatedAt: Date.now(),
              messages: [...conv.messages, userMessage],
            }
          : conv
      )
    );

    setInputText("");
    setErrorMsg("");
    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question, history }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Erreur lors de la requête au serveur.");
      }

      const assistantMessage = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        text: data.answer,
        sources: data.sources || [],
      };

      setConversations((prev) =>
        prev.map((conv) =>
          conv.id === currentConvId
            ? {
                ...conv,
                updatedAt: Date.now(),
                messages: [...conv.messages, assistantMessage],
              }
            : conv
        )
      );
    } catch (err) {
      setErrorMsg(
        err.message || "Impossible de joindre le serveur backend FastAPI."
      );
    } finally {
      setLoading(false);
    }
  };

  const renderMessage = ({ item }) => {
    const isUser = item.role === "user";

    return (
      <View
        style={[
          styles.messageWrapper,
          isUser ? styles.userWrapper : styles.assistantWrapper,
        ]}
      >
        <View
          style={[
            styles.bubble,
            isUser ? styles.userBubble : styles.assistantBubble,
          ]}
        >
          <Text style={[styles.messageText, isUser && styles.userText]}>
            {item.text}
          </Text>

          {!isUser && item.sources && item.sources.length > 0 && (
            <View style={styles.sourcesBox}>
              <Text style={styles.sourcesTitle}>Sources :</Text>
              {item.sources.slice(0, 5).map((src, idx) => (
                <Text key={idx} style={styles.sourceItem}>
                  • {src.source} | {src.product} ({src.year})
                </Text>
              ))}
            </View>
          )}
        </View>
      </View>
    );
  };

  const sortedConversations = [...conversations].sort(
    (a, b) => b.updatedAt - a.updatedAt
  );

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />

      {/* Barre d'en-tête avec bouton Historique (☰) et Nouveau chat (+ Nouveau) */}
      <View style={styles.header}>
        <TouchableOpacity
          style={styles.headerButton}
          onPress={() => setHistoryVisible(true)}
        >
          <Text style={styles.headerButtonText}>☰</Text>
        </TouchableOpacity>

        <View style={styles.headerCenter}>
          <Text style={styles.headerTitle} numberOfLines={1}>
            Agriculture Marocaine
          </Text>
          <Text style={styles.headerSubtitle} numberOfLines={1}>
            {activeConversation?.title || "Assistant RAG"}
          </Text>
        </View>

        <TouchableOpacity style={styles.newChatButton} onPress={handleNewChat}>
          <Text style={styles.newChatText}>+ Nouveau</Text>
        </TouchableOpacity>
      </View>

      {/* Tiroir / Modal de l'historique des conversations */}
      <Modal
        visible={historyVisible}
        transparent
        animationType="fade"
        onRequestClose={() => setHistoryVisible(false)}
      >
        <View style={styles.modalOverlay}>
          <View style={styles.drawer}>
            <View style={styles.drawerHeader}>
              <Text style={styles.drawerTitle}>Historique</Text>
              <TouchableOpacity onPress={() => setHistoryVisible(false)}>
                <Text style={styles.closeText}>✕</Text>
              </TouchableOpacity>
            </View>

            <TouchableOpacity
              style={styles.drawerNewButton}
              onPress={handleNewChat}
            >
              <Text style={styles.drawerNewButtonText}>
                + Nouvelle conversation
              </Text>
            </TouchableOpacity>

            <FlatList
              data={sortedConversations}
              keyExtractor={(item) => item.id}
              renderItem={({ item }) => {
                const isActive = item.id === activeId;
                return (
                  <View
                    style={[
                      styles.historyItem,
                      isActive && styles.historyItemActive,
                    ]}
                  >
                    <TouchableOpacity
                      style={styles.historyTitleBtn}
                      onPress={() => handleSelectChat(item.id)}
                    >
                      <Text
                        style={[
                          styles.historyTitle,
                          isActive && styles.historyTitleActive,
                        ]}
                        numberOfLines={1}
                      >
                        {item.title}
                      </Text>
                    </TouchableOpacity>

                    <TouchableOpacity
                      style={styles.deleteBtn}
                      onPress={() => handleDeleteChat(item.id)}
                    >
                      <Text style={styles.deleteText}>✕</Text>
                    </TouchableOpacity>
                  </View>
                );
              }}
            />
          </View>
          <TouchableOpacity
            style={styles.modalBackdrop}
            onPress={() => setHistoryVisible(false)}
          />
        </View>
      </Modal>

      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
        keyboardVerticalOffset={Platform.OS === "ios" ? 10 : 0}
      >
        <FlatList
          ref={flatListRef}
          data={messages}
          keyExtractor={(item) => item.id}
          renderItem={renderMessage}
          contentContainerStyle={styles.chatList}
          onContentSizeChange={() =>
            flatListRef.current?.scrollToEnd({ animated: true })
          }
        />

        {loading && (
          <View style={styles.loadingRow}>
            <ActivityIndicator size="small" color="#2E7D32" />
            <Text style={styles.loadingText}>Recherche et génération...</Text>
          </View>
        )}

        {errorMsg ? (
          <View style={styles.errorBanner}>
            <Text style={styles.errorText}>{errorMsg}</Text>
          </View>
        ) : null}

        <View style={styles.inputRow}>
          <TextInput
            style={styles.input}
            placeholder="Posez votre question agricole..."
            placeholderTextColor="#7A8A7D"
            value={inputText}
            onChangeText={setInputText}
            multiline
          />
          <TouchableOpacity
            style={[
              styles.sendButton,
              (!inputText.trim() || loading) && styles.sendButtonDisabled,
            ]}
            onPress={sendQuestion}
            disabled={!inputText.trim() || loading}
          >
            <Text style={styles.sendButtonText}>Envoyer</Text>
          </TouchableOpacity>
        </View>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  flex: {
    flex: 1,
  },
  container: {
    flex: 1,
    backgroundColor: "#F2F7F3",
  },
  header: {
    backgroundColor: "#2E7D32",
    paddingTop: Platform.OS === "android" ? 40 : 14,
    paddingBottom: 12,
    paddingHorizontal: 14,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  headerButton: {
    padding: 6,
    marginRight: 8,
  },
  headerButtonText: {
    color: "#FFFFFF",
    fontSize: 22,
    fontWeight: "700",
  },
  headerCenter: {
    flex: 1,
    marginRight: 8,
  },
  headerTitle: {
    color: "#FFFFFF",
    fontSize: 18,
    fontWeight: "700",
  },
  headerSubtitle: {
    color: "#C8E6C9",
    fontSize: 12,
    marginTop: 1,
  },
  newChatButton: {
    backgroundColor: "#1B5E20",
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
  },
  newChatText: {
    color: "#FFFFFF",
    fontSize: 13,
    fontWeight: "600",
  },
  modalOverlay: {
    flex: 1,
    flexDirection: "row",
    backgroundColor: "rgba(0,0,0,0.4)",
  },
  modalBackdrop: {
    flex: 1,
  },
  drawer: {
    width: "78%",
    maxWidth: 320,
    backgroundColor: "#FFFFFF",
    paddingTop: Platform.OS === "android" ? 40 : 50,
    paddingHorizontal: 14,
    paddingBottom: 20,
  },
  drawerHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 14,
  },
  drawerTitle: {
    fontSize: 18,
    fontWeight: "700",
    color: "#1B5E20",
  },
  closeText: {
    fontSize: 20,
    color: "#4F6352",
    padding: 4,
  },
  drawerNewButton: {
    backgroundColor: "#2E7D32",
    borderRadius: 10,
    paddingVertical: 10,
    alignItems: "center",
    marginBottom: 14,
  },
  drawerNewButtonText: {
    color: "#FFFFFF",
    fontWeight: "600",
    fontSize: 14,
  },
  historyItem: {
    flexDirection: "row",
    alignItems: "center",
    paddingVertical: 10,
    paddingHorizontal: 10,
    borderRadius: 8,
    marginBottom: 6,
    backgroundColor: "#F6FAF7",
  },
  historyItemActive: {
    backgroundColor: "#E8F5E9",
    borderWidth: 1,
    borderColor: "#2E7D32",
  },
  historyTitleBtn: {
    flex: 1,
    marginRight: 8,
  },
  historyTitle: {
    fontSize: 14,
    color: "#1F2920",
  },
  historyTitleActive: {
    fontWeight: "700",
    color: "#1B5E20",
  },
  deleteBtn: {
    paddingHorizontal: 6,
    paddingVertical: 2,
  },
  deleteText: {
    color: "#C62828",
    fontSize: 15,
    fontWeight: "600",
  },
  chatList: {
    padding: 14,
    paddingBottom: 20,
  },
  messageWrapper: {
    marginBottom: 12,
    flexDirection: "row",
  },
  userWrapper: {
    justifyContent: "flex-end",
  },
  assistantWrapper: {
    justifyContent: "flex-start",
  },
  bubble: {
    maxWidth: "85%",
    borderRadius: 14,
    padding: 12,
  },
  userBubble: {
    backgroundColor: "#2E7D32",
    borderBottomRightRadius: 4,
  },
  assistantBubble: {
    backgroundColor: "#FFFFFF",
    borderWidth: 1,
    borderColor: "#D8E5DA",
    borderBottomLeftRadius: 4,
  },
  messageText: {
    fontSize: 15,
    lineHeight: 21,
    color: "#1F2920",
  },
  userText: {
    color: "#FFFFFF",
  },
  sourcesBox: {
    marginTop: 10,
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: "#E4ECE5",
  },
  sourcesTitle: {
    fontSize: 12,
    fontWeight: "700",
    color: "#2E7D32",
    marginBottom: 4,
  },
  sourceItem: {
    fontSize: 12,
    color: "#4F6352",
    marginBottom: 2,
  },
  loadingRow: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 16,
    paddingVertical: 8,
  },
  loadingText: {
    marginLeft: 8,
    color: "#2E7D32",
    fontSize: 13,
  },
  errorBanner: {
    backgroundColor: "#FFEBEE",
    borderTopWidth: 1,
    borderTopColor: "#FFCDD2",
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  errorText: {
    color: "#C62828",
    fontSize: 13,
  },
  inputRow: {
    flexDirection: "row",
    alignItems: "flex-end",
    padding: 10,
    backgroundColor: "#FFFFFF",
    borderTopWidth: 1,
    borderTopColor: "#DCE7DD",
  },
  input: {
    flex: 1,
    minHeight: 42,
    maxHeight: 110,
    backgroundColor: "#F6FAF7",
    borderWidth: 1,
    borderColor: "#CFE0D1",
    borderRadius: 20,
    paddingHorizontal: 14,
    paddingVertical: 10,
    fontSize: 15,
    color: "#1F2920",
  },
  sendButton: {
    marginLeft: 8,
    backgroundColor: "#2E7D32",
    borderRadius: 20,
    paddingHorizontal: 16,
    paddingVertical: 11,
    justifyContent: "center",
  },
  sendButtonDisabled: {
    backgroundColor: "#9CC39E",
  },
  sendButtonText: {
    color: "#FFFFFF",
    fontWeight: "600",
    fontSize: 14,
  },
});
